"""Retrieval over the clinic's documents, for the faq node.

Ingest (`clinic-agent ingest`): data/docs/*.md → one chunk per "## " section → embed
with a multilingual model → upsert into doc_chunks. Unchanged sections are skipped and
sections that no longer exist are deleted, so it can be rerun any time.

Search (one FAQ question):

    query ─┬─► vector search (pgvector, cosine) ─┐
           └─► full-text search (Postgres) ──────┴─► RRF merge ─► reranker ─► top k

Each stage can be switched off in config (RAG_VECTOR, RAG_FTS, RAG_RERANK), so the
evaluation can measure what each one adds.

Live facts (doctors, fees, timings, slots, bookings) are not here: they stay in SQL.
"""

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from clinic_agent.db import Chunk, Database

log = logging.getLogger(__name__)

RRF_K = 60  # the constant from the original RRF paper; dampens the top ranks
EMBED_DIM = 1024  # must match vector(1024) in db/003_rag.sql

# Words too common to help full-text search. Postgres's 'simple' setting keeps every
# word, and ts_rank has no IDF, so "hai" or "the" would otherwise match everything.
STOPWORDS = sorted(
    {
        # English
        "a", "an", "the", "is", "are", "am", "do", "does", "did", "can", "i", "you", "we",
        "my", "your", "our", "to", "of", "for", "in", "on", "at", "and", "or", "it", "be",
        "what", "how", "when", "where", "which", "who", "there", "any", "me", "with",
        "please", "tell", "about", "have", "has", "will", "should", "need",
        # Hinglish
        "hai", "hain", "ho", "kya", "ka", "ki", "ke", "ko", "se", "mein", "main",
        "aur", "ya", "bhi", "kaise", "kab", "kahan", "kitna", "kitni", "kitne",
        "mujhe", "mera", "meri", "mere", "aap", "aapke", "hum", "hamare", "kar", "karna",
        "sakte", "sakta", "sakti", "chahiye", "ji", "na", "nahi", "par", "pe", "wala",
        "wale", "wali", "batao", "bataiye",
        # Hindi (Devanagari)
        "है", "हैं", "क्या", "का", "की", "के", "को", "से", "में", "और", "या", "भी", "कैसे",
        "कब", "कहाँ", "कितना", "कितनी", "मुझे", "मेरा", "मेरी", "आप", "आपके", "हम", "पर",
        "चाहिए", "जी", "नहीं",
    }
)  # fmt: skip


# ---------- Reading documents ----------


@dataclass(frozen=True)
class Section:
    """One "## " section of a document: the unit that is embedded and retrieved."""

    doc_id: str
    doc_title: str
    doc_type: str
    lang: str
    section: str
    position: int
    content: str

    @property
    def text(self) -> str:
        """What gets embedded: the title and heading give a short section its context."""
        return f"{self.doc_title}\n{self.section}\n{self.content}"


def read_docs(folder: str | Path) -> list[Section]:
    """Every section of every .md file in the folder.

    A file starts with `key: value` lines (id, title, lang, type), then a blank line,
    then sections that each start with "## ".
    """
    sections: list[Section] = []
    for path in sorted(Path(folder).glob("*.md")):
        sections += parse_doc(path.read_text(encoding="utf-8"), path.stem)
    return sections


def parse_doc(text: str, expected_id: str) -> list[Section]:
    header, _, body = text.partition("\n\n")
    meta = dict(line.split(":", 1) for line in header.splitlines())
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    missing = {"id", "title", "lang", "type"} - meta.keys()
    if missing:
        raise ValueError(f"{expected_id}: header is missing {sorted(missing)}")
    if meta["id"] != expected_id:
        raise ValueError(f"{expected_id}: id is {meta['id']!r}, but must match the file name")
    if meta["lang"] not in ("en", "hi"):
        raise ValueError(f"{expected_id}: lang must be en or hi")

    sections: list[Section] = []
    for position, block in enumerate(body.split("\n## ")):
        heading, _, content = block.removeprefix("## ").partition("\n")
        if not heading.strip() or not content.strip():
            raise ValueError(f"{expected_id}: every section needs a '## heading' and text")
        if any(s.section == heading.strip() for s in sections):
            raise ValueError(f"{expected_id}: section {heading.strip()!r} appears twice")
        sections.append(
            Section(
                meta["id"],
                meta["title"],
                meta["type"],
                meta["lang"],
                heading.strip(),
                position,
                " ".join(content.split()),
            )
        )
    return sections


def content_hash(section: Section, model_name: str) -> str:
    """Changes when the text or the embedding model changes: then it must be re-embedded."""
    return hashlib.sha256(f"{model_name}\n{section.text}".encode()).hexdigest()


# ---------- Models ----------


class Embedder:
    """A sentence-transformers embedding model, loaded on first use (it takes seconds)."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        # Normalised vectors: cosine distance and dot product give the same order.
        return self._model.encode(texts, normalize_embeddings=True).tolist()


class Reranker:
    """A cross-encoder: reads the question and a chunk together and scores the pair.
    Slower than vector search, so it only sees the few candidates the searches found."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model.predict([(query, t) for t in texts]).tolist()


# ---------- Ingestion ----------


async def ingest(db: Database, embedder, clinic_id: int, sections: list[Section]) -> dict:
    """Make doc_chunks match `sections`. Returns how many were added, updated, unchanged
    and deleted."""
    existing = await db.chunk_hashes(clinic_id)
    changed = [
        s
        for s in sections
        if existing.get((s.doc_id, s.section)) != content_hash(s, embedder.model_name)
    ]
    if changed:
        vectors = await asyncio.to_thread(embedder.embed, [s.text for s in changed])
        if len(vectors[0]) != EMBED_DIM:
            raise ValueError(
                f"{embedder.model_name} gives {len(vectors[0])} numbers per text, but "
                f"doc_chunks.embedding holds {EMBED_DIM}. Change db/003_rag.sql to match."
            )
        for s, vector in zip(changed, vectors, strict=True):
            await db.save_chunk(clinic_id, s, content_hash(s, embedder.model_name), vector)
    keep = {(s.doc_id, s.section) for s in sections}
    deleted = await db.delete_chunks_except(clinic_id, keep)
    added = sum((s.doc_id, s.section) not in existing for s in changed)
    return {
        "added": added,
        "updated": len(changed) - added,
        "unchanged": len(sections) - len(changed),
        "deleted": deleted,
    }


# ---------- Search ----------


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank) over the lists an id is in.

    It uses only ranks, so vector distances and full-text scores never need to be put
    on the same scale."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


@dataclass
class SearchResult:
    query: str
    chunks: list[Chunk]
    scores: list[float | None]  # reranker scores, or None when the reranker is off
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class Retriever:
    """Hybrid search over doc_chunks. Every switch here is a config setting."""

    db: Database
    embedder: Embedder
    reranker: Reranker | None = None
    use_vector: bool = True
    use_fts: bool = True
    candidates: int = 20  # taken from each search before merging
    top_k: int = 4  # chunks handed to the LLM
    min_score: float | None = None  # reranker score below this counts as "not relevant"
    query_mode: str = "both"  # raw | rewrite | both: what text is searched

    def __post_init__(self) -> None:
        if not (self.use_vector or self.use_fts):
            raise ValueError("turn on at least one of vector search and full-text search")

    def query_for(self, caller_text: str, search_query: str | None) -> str:
        """raw: the caller's words. rewrite: the router's English search query (falls
        back to raw if the router gave none). both: the two joined."""
        if self.query_mode == "raw" or not search_query:
            return caller_text
        if self.query_mode == "rewrite":
            return search_query
        return f"{search_query}\n{caller_text}"

    async def warm_up(self) -> None:
        """Load the models now (several seconds), not during the caller's first question."""
        await asyncio.to_thread(self.embedder.embed, ["warm up"])
        if self.reranker:
            await asyncio.to_thread(self.reranker.score, "warm up", ["warm up"])

    async def search(self, clinic_id: int, query: str) -> SearchResult:
        timings: dict[str, float] = {}
        rankings: list[list[int]] = []
        found: dict[int, Chunk] = {}

        if self.use_vector:
            started = time.perf_counter()
            [vector] = await asyncio.to_thread(self.embedder.embed, [query])
            timings["embed_ms"] = _ms(started)
            started = time.perf_counter()
            hits = await self.db.vector_search(clinic_id, vector, self.candidates)
            timings["vector_ms"] = _ms(started)
            rankings.append([c.id for c in hits])
            found |= {c.id: c for c in hits}
        if self.use_fts:
            started = time.perf_counter()
            hits = await self.db.text_search(clinic_id, query, self.candidates, STOPWORDS)
            timings["fts_ms"] = _ms(started)
            rankings.append([c.id for c in hits])
            found |= {c.id: c for c in hits}

        ids = rrf(rankings) if len(rankings) > 1 else rankings[0]
        chunks = [found[i] for i in ids][: self.candidates]
        scores: list[float | None] = [None] * len(chunks)

        if self.reranker and chunks:
            started = time.perf_counter()
            raw = await asyncio.to_thread(self.reranker.score, query, [c.text for c in chunks])
            timings["rerank_ms"] = _ms(started)
            ranked = sorted(zip(raw, chunks, strict=True), key=lambda p: -p[0])
            if self.min_score is not None:
                ranked = [p for p in ranked if p[0] >= self.min_score]
            scores = [score for score, _ in ranked]
            chunks = [chunk for _, chunk in ranked]

        return SearchResult(query, chunks[: self.top_k], scores[: self.top_k], timings)


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
