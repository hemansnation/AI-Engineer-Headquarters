# 13.2 Design RAG over company documents

A short answer frame for question answering over internal documents, with permissions.

[DIAGRAM: an offline path where connectors, parsing, chunking and indexing store each chunk with its permissions, and an online path where the query is rewritten, searched with a permission filter, reranked and answered with citations or refused.]

1. clarify: document types (PDFs with tables, slides, wiki pages, tickets), how often they change, the permission model, languages, whether data can leave the network, and the kinds of questions that matter
2. components: connectors with incremental sync and delete handling, layout-aware parsing, chunks split by section with metadata, embeddings plus a BM25 index, query rewriting, a reranker, and answer generation with citations
3. data flow: offline, documents are parsed, chunked, embedded and indexed with their permissions, and online, the query is rewritten, searched with a filter on the user's permissions, reranked and answered, or the system says it doesn't know
4. trade-offs: permissions enforced in retrieval and never in the prompt, hybrid search so exact terms like error codes still match, and an abstain threshold that trades wrong answers for unanswered ones
5. evaluate: recall@k on labeled questions for retrieval, faithfulness on sampled answers, permission leak tests in CI, and questions the documents can't answer
6. cost and latency: embedding the corpus is a one-time batch job, reranking only the top candidates keeps latency down, and index freshness lag is a metric you watch

Size it out loud, for example 200000 documents at about 10 chunks each is 2 million chunks, which at 1024 dimensions in 32-bit floats is about 8 GB of vectors before index overhead.

## What breaks in production

- a deleted document, or one whose permissions changed, still sitting in the index
- tables flattened into plain text during parsing, so their rows can't be found
- a follow-up question that only makes sense after the previous one, searched on its own

## Try it

Ask your RAG system 5 questions as a user who shouldn't see a certain document, and check that no chunk from it comes back.

---

Part 1: Concepts > Interview corner | Last checked: December 2026

Previous: [13.1 How to answer an AI system design question](./13-01-how-to-answer-an-ai-system-design-question.md) | Next: [13.3 Design a semantic cache](./13-03-design-a-semantic-cache.md)

Related: [5.2 RAG pipeline end to end: ingest and query](../05-retrieval-and-rag/05-02-rag-pipeline-end-to-end-ingest-and-query.md), [5.11 Metadata filters and access control](../05-retrieval-and-rag/05-11-metadata-filters-and-access-control.md), [7.8 Evaluating RAG: retrieval and answer separately](../07-evals/07-08-evaluating-rag-retrieval-and-answer-separately.md)

Go deeper: [Design RAG for internal docs](https://www.masterdexter.io/learn/career-and-interviews/questions/design-rag-for-internal-docs)
