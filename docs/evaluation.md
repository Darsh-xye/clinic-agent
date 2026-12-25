# Evaluation of document answers (RAG)

How the FAQ answers are measured, what the numbers are, and why the failures
happen. Every number here comes from `eval/results/` and can be regenerated with:

```bash
uv run clinic-agent ingest
```

```bash
uv run python eval/rag_eval.py --split dev
```

(`--split test` for the test split, `--steps retrieval` for the search part alone,
which needs no API key.)

## Status

| Part | Dev split (21 questions) | Test split (45 questions) |
|---|---|---|
| Retrieval ablation (local, no API) | done | done |
| Answers + judge (Groq) | done | done |
| Judge vs. human labels | waiting for your labels | waiting for your labels |

The Groq free tier allows 100 requests a day for gpt-oss-120b. Every call is cached in
`eval/results/cache/`, so rerunning the same command continues where it stopped and
never pays for a call twice. The test split was not looked at while choosing settings.

## The question set

`eval/rag_questions.jsonl`: 66 questions, 22 each in English, Hindi (Devanagari) and
Hinglish (Roman-script Hindi). 11 are unanswerable from the documents (knee surgery,
MRI, home visits by doctors...) and should be declined. Fields: `id`, `split`,
`language`, `question`, `expected_answer`, `relevant_sources` (document ids, or
`clinic-records` for facts that live in SQL), `answerable`.

The split is fixed by id: 01, 04, 07, 10, 13, 16 and 19 of each language are dev (21
questions), the rest are test (45). Dev is for choosing settings; test is for the final
numbers.

**Caveat:** the questions were drafted by the assistant (`author: assistant-draft`,
`reviewed: false`), not by a person. They need a human review before the numbers mean
much. Edit the file and set `reviewed: true` on rows you have checked.

## Metrics

| Metric | Meaning |
|---|---|
| recall@5 | share of the relevant documents that appear in the top 5 chunks |
| MRR | 1 / rank of the first relevant chunk (1.0 = always first) |
| correctness | LLM judge (gpt-oss-20b, a different model from the one answering): correct = 1, partial = 0.5, incorrect = 0 |
| faithfulness | judge: every claim in the answer is supported by the chunks and SQL facts shown |
| refusal accuracy | the answer's `answerable` flag matches the label |
| reply in caller's script | Hindi answers in Devanagari, English and Hinglish in Roman letters |
| turn ms | router + search + answer, measured on the successful call only (rate-limit waits excluded) |
| cost / query | tokens × Groq's list price (`eval/prices.json`, with source and date); the judge is not included |

Retrieval metrics leave out unanswerable questions and questions answered only from SQL.

## Retrieval ablation (dev)

From `eval/results/rag_dev_summary.md` (18 questions with a relevant document; search
on this machine's CPU, 4 threads, no GPU; models loaded before timing):

| Search set-up | recall@5 | MRR | hi MRR | hinglish R@5 / MRR | median ms | p95 ms |
|---|---|---|---|---|---|---|
| vector, raw query | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 155 | 176 |
| vector + fts, raw query | 0.94 | 0.86 | 0.72 | 0.83 / 0.86 | 136 | 182 |
| vector + fts + rerank, raw query | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 3623 | 4184 |
| vector, rewrite + raw query | 1.00 | 0.94 | 1.00 | 1.00 / 0.81 | 217 | 250 |
| vector + fts, rewrite + raw query | 0.94 | 0.92 | 1.00 | 0.83 / 0.77 | 219 | 272 |
| vector + fts + rerank, rewrite + raw query | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 4040 | 4457 |
| vector + fts + rerank (10 candidates), rewrite + raw | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 2002 | 2191 |

"rewrite" is the English search query the router writes; "rewrite + raw" searches with
both it and the caller's own words.

**Decision: vector search on the caller's words is the default** (`RAG_FTS=false`,
`RAG_RERANK=false`, `RAG_QUERY=raw`). On dev it is as good as the full pipeline and
about 20 times faster. The reranker fixes everything full-text search breaks, but costs
2–4 s per question on CPU, which is more than the whole rest of the turn. The full
pipeline stays one setting away.

This is a decision on 18 questions, so it is weak evidence: the test split, and a
bigger corpus, may show cases where full-text search or the reranker are needed (exact
test names such as "HbA1c" are the classic case).

## Why full-text search hurts here

Looking at the questions where adding full-text search lowered the rank
(`eval/results/rag_dev_retrieval.jsonl`):

- **Hindi questions pull in the Hindi documents.** hi-04 (tea before a sugar test),
  hi-10 and hi-16 all got `hi-diabetes-camp` or `hi-senior-citizens` at the top. The
  answer is in an English document; the Hindi ones only share common Devanagari words
  with the question. Postgres' `simple` configuration has no Hindi stemming or
  stopwords, and the small stopword list in `rag.py` doesn't catch them all.
- **Roman script can't match Devanagari.** hg-16, "dengue test ki report kab milegi?":
  the answer is in `hi-fever-season`, written in Devanagari. Full-text search matched
  "test" and "report" in English lab documents instead, and RRF pushed the right
  document out of the top 5 (recall 0). Vector search (bge-m3) matches across scripts,
  which is why it handles this.

The fix, if full-text search is turned back on, would be a weight below 1 for it in
RRF, or running it only when the question has Latin-script terms such as test names.
Not done, because nothing on dev needs it.

## Retrieval ablation (test)

From `eval/results/rag_test_summary.md` (34 questions with a relevant document). This
is the first time the test split was used; the default above was chosen before it.

| Search set-up | recall@5 | MRR | en MRR | hi MRR | hinglish MRR | median ms | p95 ms |
|---|---|---|---|---|---|---|---|
| vector, raw query (default) | 1.00 | 0.94 | 1.00 | 0.91 | 0.89 | 200 | 282 |
| vector + fts, raw query | 0.91 | 0.77 | 0.81 | 0.65 | 0.85 | 255 | 380 |
| vector + fts + rerank, raw query | 1.00 | 0.96 | 1.00 | 1.00 | 0.89 | 4649 | 5530 |
| vector, rewrite + raw query | 1.00 | 0.93 | 0.96 | 0.91 | 0.91 | 370 | 452 |
| vector + fts, rewrite + raw query | 0.94 | 0.88 | 0.85 | 0.91 | 0.89 | 326 | 443 |
| vector + fts + rerank, rewrite + raw query | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 5135 | 6120 |
| vector + fts + rerank (10 candidates), rewrite + raw | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2832 | 3445 |

The test runs were on a different (slower) machine from the dev runs, so compare
latencies within a table, not across them.

**The dev decision holds.** Vector search alone still finds every relevant document in
the top 5. Its MRR drops to 0.94 because in four questions the right document is second
or third, not first (`eval/results/rag_test_retrieval.jsonl`): hi-02 (Sunday hours:
`hi-holidays` first), hi-03 (address: `clinic-contact` first), hg-06 (fasting hours for
a sugar test: `hi-diabetes-camp` first, the right one third) and hg-11 (ECG charge:
`services-ecg` first, the price list second). The LLM sees the top 4 chunks, so the
right section reached it every time. Only the full pipeline gets every one first, at
about 25 times the cost in time.

Rank still matters a little: for hg-06 the right section was the 4th chunk shown, behind
the diabetes camp and two price lists, and the model declined instead of answering
(see the test answers below). It is the one case on either split where the reranker,
which puts the fasting section first, might have changed the answer (not tested).

**Full-text search fails the same way as on dev, from the other side.** en-17 ("Is the
clinic closed on Diwali?") and en-18 ("Is there a free sugar test camp?") are English
questions whose answers are in Hindi documents (`hi-holidays`, `hi-diabetes-camp`).
English words can't match Devanagari, so full-text search returned only English
documents and RRF pushed the right ones out of the top 5. On hi-03 it filled the top 4
with Hindi documents that share common words with the question.

## Answers (dev, all 21)

From `eval/results/rag_dev_summary.md`:

| Language | n | correctness | faithfulness | refusal accuracy | reply in caller's script | turn ms median | p95 | cost / query (USD) |
|---|---|---|---|---|---|---|---|---|
| en | 7 | 0.93 | 100% | 100% | 100% | 1501 | 1884 | 0.000936 |
| hi | 7 | 0.79 | 100% | 100% | 86% | 1273 | 1624 | 0.000941 |
| hinglish | 7 | 0.93 | 100% | 100% | 100% | 1185 | 1570 | 0.000958 |
| all | 21 | 0.88 | 100% | 100% | 95% | 1362 | 1710 | 0.000945 |

Every one of the 3 unanswerable dev questions was declined, and every answerable one
was answered. 7 questions per language is too few to call one language better.

### Failures

- **Correct but short (5 "partial", none wrong).** en-01 and hi-01 ("do you accept
  cheques?") answered "No" without listing what is accepted; hi-04 (tea before a sugar
  test) left out the 10–12 hour fast; hi-16 (cancellation charge) left out "cancel at
  least 2 hours before"; hg-04 (reports at lunch time) left out that doctors don't sit
  then. The expected answers include those details, so the judge marked them partial.
  A short answer may be right on a phone call; decide when you review the questions.
  Four of the five are Hindi or Hinglish, which is why Hindi has the lowest score.
- **Hindi decline in Roman letters (1).** hi-19 (physiotherapy, unanswerable) was
  routed as Hindi but declined in Roman-script Hindi: "Mujhe is baare mein jaankari
  nahi hai...". The decline itself was right. The script check caught it (86% for hi).
- **English questions answered in Hinglish (2).** en-10 (Ayushman Bharat) and en-13
  (free follow-up) were tagged `hinglish` by the router, so the answer came back in
  Hinglish. The judge still marked them correct, and the script check can't see it
  (both are Roman letters). The router decides the reply language; it guesses wrong on
  some short English questions after a Hinglish greeting. The router comparison
  (Phase 3) measures intents, not this.

## Answers (test, all 45)

From `eval/results/rag_test_summary.md`:

| Language | n | correctness | faithfulness | refusal accuracy | reply in caller's script | turn ms median | p95 | cost / query (USD) |
|---|---|---|---|---|---|---|---|---|
| en | 15 | 0.83 | 100% | 100% | 100% | 1180 | 1989 | 0.000932 |
| hi | 15 | 0.87 | 100% | 100% | 60% | 1272 | 2642 | 0.000939 |
| hinglish | 15 | 0.90 | 100% | 93% | 100% | 1472 | 2639 | 0.000954 |
| all | 45 | 0.87 | 100% | 98% | 87% | 1294 | 2612 | 0.000942 |

Every one of the 8 unanswerable test questions was declined. Faithfulness is 100%: the
judge found no claim that wasn't in the chunks or SQL facts. One answer was wrong.

### Failures

- **Hindi answers in Roman letters (6 of 15).** hi-15 (medical certificate fee),
  hi-17 (pharmacy nearby), hi-18 (Dr. Iyer's fee), and the three declines hi-20 (who
  owns the clinic), hi-21 (video consultation) and hi-22 (blood donation camp). All six
  were routed as Hindi, and the prompt says "written in Devanagari script", but they
  came back as Roman-script Hindi, e.g. "Dr. Priya Iyer ki consultation fee 800 rupees
  hai." With hi-19 on dev, that's **7 of 22 Hindi answers**, the biggest problem this
  evaluation found. **Every Hindi decline (4 of 4) was in Roman letters**; normal Hindi
  answers go wrong less often (3 of 18). The cause isn't established: the call opens
  with a Roman-script greeting, and the records the model reads (doctor names,
  "consultation fee") are in English. A fix to try, then re-measure on dev: in the faq
  node, if a Hindi answer has no Devanagari, ask the LLM once more to rewrite it in
  Devanagari.
- **One wrong answer: a false decline.** hg-06, "sugar test ke liye kitne ghante
  bhookha rehna hai?": the fasting section was the 4th chunk shown (see above), and the
  model said it didn't have the information. This is the only answerable question on
  either split that was declined.
- **Correct but short (10 "partial").** en-02, en-05, en-06, en-12, en-17, hi-03,
  hi-12, hi-14, hi-15 and hg-08: each answer is right but leaves out a detail from the
  expected answer (two-wheeler parking, the 7–10 AM window for home collection, "the
  day after Diwali" too, the documents an insurance claim needs). Same pattern as dev.
  "The day after Diwali" and the insurance documents are the ones a caller would miss.

## The judge

The judge is gpt-oss-20b: a different, smaller model than the one answering, to avoid
a model grading itself. It sees the question, the expected answer, the chunks and SQL
facts the answer model saw, and the answer.

It isn't trusted until it agrees with a person. `eval/results/to_label_dev.jsonl` has
one row per judged answer; copy rows to `eval/human_labels.jsonl` and fill in
`human_correctness` (correct / partial / incorrect) and `human_faithful` (true / false).
The next run reports raw agreement and Cohen's kappa for 20+ labels.

## Limitations

- 34 short, fictional documents. Real clinics have longer, messier ones; chunking by
  section may not hold up.
- Assistant-drafted questions, not yet reviewed.
- Latency is this machine's CPU; a GPU would change the reranker's cost completely.
- One fixed greeting before every question; real calls have longer histories.
