# 5.8 Hybrid search

Why you combine keyword search and vector search, and how the 2 result lists are merged.

[DIAGRAM: one question going to a keyword (BM25) search and a vector search in parallel, each returning a ranked list, and reciprocal rank fusion merging the 2 lists into one by position.]

Hybrid search runs 2 searches on the same question, a keyword search and a vector search, and merges the results into one list.

Vector search finds text with similar meaning even when the words differ, like refund policy and money back rules, but it often misses exact terms.

Keyword search, usually BM25, finds exact words like error codes, product ids and names, but it misses paraphrases.

So hybrid search covers the gaps of each, which matters most when your users type identifiers or rare terms.

The 2 result lists have scores on different scales, so a common way to merge them is reciprocal rank fusion, which combines the position of each chunk in both lists instead of their raw scores.

Many search engines and vector databases support hybrid search directly, so check yours before you build the merge yourself.

Test it with your own questions, because if your users never search for exact terms, the extra index may not add much.

## What breaks in production

- a keyword tokenizer that splits a code like ERR-4012 into pieces, so the exact match is lost
- the keyword index and the vector index updated at different times, so they return different versions of a document
- merge weights tuned on 3 questions and never checked again

## Try it

Collect 10 questions that contain an exact code or name and 10 that don't, and compare vector, keyword and hybrid search on both sets.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.7 Similarity search](./05-07-similarity-search.md) | Next: [5.9 Reranking](./05-09-reranking.md)

Related: [C8 Keyword search (BM25) vs vector search vs hybrid](../../which-one-to-choose/08-keyword-search-bm25-vs-vector-search-vs-hybrid.md), [5.7 Similarity search](./05-07-similarity-search.md), [5.9 Reranking](./05-09-reranking.md)

Go deeper: [Hybrid search](https://www.masterdexter.io/learn/retrieval-and-rag/hybrid-search)
