# 5.7 Similarity search

How search picks the closest chunks to a question, and why closest is not always relevant.

[DIAGRAM: a question vector with its 5 nearest chunk vectors circled and their scores shown, including one case where none of the 5 chunks is about the question but all are still returned.]

Similarity search takes the vector of the user's question, compares it with the stored chunk vectors, and returns the top k closest chunks.

The comparison uses a distance metric, usually cosine similarity, dot product or Euclidean distance, and you should use the one your embedding model was designed for.

The score tells you which chunks are closer than others, but it is not a probability, and a score threshold that works for one model doesn't carry over to another.

Search always returns k results, even when nothing in your data answers the question, so without a minimum score or a check on the results, the model gets 5 unrelated chunks and writes an answer from them anyway.

Choosing k is a trade-off, because too few chunks can miss the answer and too many add tokens and noise to the prompt.

Questions and documents are also written differently, a short question against a long paragraph, so the closest chunk is not always the one that answers, which is why query rewriting and reranking exist.

## What breaks in production

- an off-topic question that still gets 5 chunks and a confident answer
- a similarity threshold copied from a blog post that was tested on a different embedding model
- near-duplicate chunks from copies of the same document filling the whole top k

## Try it

Ask 5 questions your documents can't answer and 5 they can, and compare the scores of what comes back for each group.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.6 Vector databases](./05-06-vector-databases.md) | Next: [5.8 Hybrid search](./05-08-hybrid-search.md)

Related: [5.8 Hybrid search](./05-08-hybrid-search.md), [5.9 Reranking](./05-09-reranking.md), [U11 How a vector index (HNSW) finds neighbours fast](../../under-the-hood/11-how-a-vector-index-hnsw-finds-neighbours-fast.md)

Go deeper: [Nearest neighbour search](https://www.masterdexter.io/learn/ai-data-structures-and-algorithms/nearest-neighbour-search)
