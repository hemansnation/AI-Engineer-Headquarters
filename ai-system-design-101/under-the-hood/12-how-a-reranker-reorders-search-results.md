# U12 How a reranker reorders search results

How a second, slower model reads each result next to the question and puts the best ones first.

[DIAGRAM: a query returning 50 candidates from vector and keyword search, a cross-encoder scoring each question and chunk pair, and the top 5 going into the LLM prompt.]

You are following one query through 2-stage search: a fast first stage that finds candidates, and a reranker that orders them.

## Step by step

1. the first stage, vector, keyword or hybrid search, returns a larger set of candidates, for example 50
2. each candidate chunk is paired with the question
3. a cross-encoder reranker reads each pair together and outputs one relevance score
4. the candidates are sorted by that score
5. you keep the top few, for example 5, and can drop anything below a score threshold
6. those chunks go into the LLM's prompt

## Why it matters

An embedding model encodes the question and the chunk separately, while a cross-encoder reads both together, so it can judge whether this chunk answers this question more precisely.

That costs one model pass per candidate, so you rerank a short list and keep the first stage fast.

A reranker can only reorder what the first stage found, so it doesn't fix a chunk that was never retrieved.

## What breaks in production

- the right chunk missing from the first 50, which no reranker can recover
- reranking hundreds of candidates per query and adding noticeable latency
- a score threshold copied from another dataset that drops good results on yours

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U11 How a vector index (HNSW) finds neighbours fast](./11-how-a-vector-index-hnsw-finds-neighbours-fast.md) | Next: [U13 How AI web search with citations works](./13-how-ai-web-search-with-citations-works.md)

Related: [5.9 Reranking](../concepts/05-retrieval-and-rag/05-09-reranking.md), [5.8 Hybrid search](../concepts/05-retrieval-and-rag/05-08-hybrid-search.md), [U11 How a vector index (HNSW) finds neighbours fast](./11-how-a-vector-index-hnsw-finds-neighbours-fast.md)

Go deeper: [Reranking](https://www.masterdexter.io/learn/retrieval-and-rag/reranking)
