# C8 Keyword search (BM25) vs vector search vs hybrid

Which kind of search finds the right chunk for the questions your users ask.

[DIAGRAM: One query going 3 ways: to a keyword index that matches exact words, to a vector index that matches meaning, and to both, with their 2 result lists merged into one ranked list.]

Keyword search with BM25 scores documents by the query words they contain, giving more weight to rare words, so it is strong at exact terms like error codes, product names and IDs.

Vector search compares embeddings, so it finds text with a similar meaning even when the words differ, like "cancel my plan" matching a page about ending a subscription.

Hybrid search runs both and merges the 2 result lists, often with reciprocal rank fusion, so a chunk found by either method can reach the top.

## How they differ

| | BM25 | Vector | Hybrid |
|---|---|---|---|
| Matches | exact words | meaning | both |
| Strong on | codes, names and IDs | paraphrased, natural questions | mixed queries |
| Weak on | synonyms and paraphrases | rare exact terms | more parts to tune and run |
| Needs | a text index | an embedding model and a vector index | both |

## Pick keyword search when

- users search with exact terms like SKUs, error codes or clause numbers
- you need a baseline that works without an embedding model

## Pick vector search when

- users ask in natural language and your documents use different words
- your content is in several languages and your embedding model supports them

## Pick hybrid when

- your queries are a mix of exact terms and natural questions, which is common in support and internal docs
- you tested both on real questions and each one misses questions the other finds

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C7 MCP vs A2A](./07-mcp-vs-a2a.md) | Next: [C9 RAG vs GraphRAG](./09-rag-vs-graphrag.md)

Related: [5.8 Hybrid search](../concepts/05-retrieval-and-rag/05-08-hybrid-search.md), [5.9 Reranking](../concepts/05-retrieval-and-rag/05-09-reranking.md), [U10 How an embedding turns text into numbers you can search](../under-the-hood/10-how-an-embedding-turns-text-into-numbers-you-can-search.md)

Go deeper: [Hybrid search](https://www.masterdexter.io/learn/retrieval-and-rag/hybrid-search)
