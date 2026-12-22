-- Clinic documents for retrieval (RAG): one row per "## " section of a file in data/docs/.
-- Safe to run again: `clinic-agent ingest` runs this file before every ingestion, so a
-- database created before this file existed gets the table too.
--
-- Live facts (doctors, fees, timings, slots, bookings) stay in the tables above. Only
-- slow-changing text (policies, preparation, insurance, profiles) goes here.

CREATE TABLE IF NOT EXISTS doc_chunks (
    id            SERIAL PRIMARY KEY,
    clinic_id     INT  NOT NULL REFERENCES clinics(id) ON DELETE CASCADE,
    doc_id        TEXT NOT NULL,          -- file's id line, e.g. 'policy-cancellation'
    doc_title     TEXT NOT NULL,
    doc_type      TEXT NOT NULL,          -- clinic, policy, doctor, insurance, tests, fees, preparation
    lang          TEXT NOT NULL CHECK (lang IN ('en', 'hi')),
    section       TEXT NOT NULL,          -- the "## " heading
    position      INT  NOT NULL,          -- order of the section in its file
    content       TEXT NOT NULL,
    -- Hash of the embedded text + model name: ingestion skips unchanged sections.
    content_hash  TEXT NOT NULL,
    -- bge-m3 gives 1024 numbers. Another embedding model with another size needs
    -- this column changed and a full re-ingest.
    embedding     vector(1024) NOT NULL,
    -- 'simple' = lowercase words, no stemming. Postgres has no Hindi dictionary, and
    -- 'simple' treats Devanagari and Roman words the same way.
    tsv           tsvector GENERATED ALWAYS AS
                  (to_tsvector('simple', doc_title || ' ' || section || ' ' || content)) STORED,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (clinic_id, doc_id, section)
);

-- Approximate nearest-neighbour search on cosine distance.
CREATE INDEX IF NOT EXISTS doc_chunks_embedding
    ON doc_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS doc_chunks_tsv ON doc_chunks USING gin (tsv);
