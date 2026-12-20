# 5.9 Reranking

How a second scoring step picks the best few chunks from a larger set of search results.

[DIAGRAM: fast search returning 50 candidate chunks, a reranker reading the question and each chunk together and giving it a new score, and only the top 5 going into the prompt.]

Reranking adds a second, more careful step after search: you retrieve a larger set of candidates, for example 50 chunks, and a reranker scores each one against the question so you keep only the best few.

First-stage search compares vectors that were computed separately for the question and the chunk, which is fast but loses detail.

A cross-encoder reranker reads the question and the chunk together in one pass, so it can judge whether the chunk answers this question, not only whether it is about the same topic.

That is more accurate but slower, which is why it runs only on the candidates and not on the whole index.

You can also use an LLM as the reranker, which usually costs more per request.

Reranking can only reorder what search returned, so if the right chunk is not in the candidate set, it won't help, and you fix that in retrieval.

Measure the latency it adds, because you pay it on every request.

## What breaks in production

- a candidate set so small that the right chunk was never there to rerank
- a reranker that adds a noticeable delay to every answer, measured only after launch
- chunks without their headings, so the reranker can't tell which section they belong to

## Try it

For 20 real questions, check where the answering chunk ranks before and after reranking, and keep the reranker only if it moves that chunk up more often than down.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.8 Hybrid search](./05-08-hybrid-search.md) | Next: [5.10 Query rewriting](./05-10-query-rewriting.md)

Related: [U12 How a reranker reorders search results](../../under-the-hood/12-how-a-reranker-reorders-search-results.md), [5.8 Hybrid search](./05-08-hybrid-search.md), [7.8 Evaluating RAG: retrieval and answer separately](../07-evals/07-08-evaluating-rag-retrieval-and-answer-separately.md)

Go deeper: [Reranking](https://www.masterdexter.io/learn/retrieval-and-rag/reranking)
