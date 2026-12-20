# 5.6 Vector databases

Where your vectors live, how they are searched fast, and when you need a dedicated database.

[DIAGRAM: a vector database holding rows of id, vector and metadata, with a query vector entering an approximate nearest neighbour index that visits only part of the collection and returns the closest rows after a metadata filter.]

A vector database stores your chunk vectors together with their ids and metadata, and finds the vectors closest to a query vector quickly.

Comparing the query with every vector works for a small collection, but it gets slow as the collection grows, so most vector databases use an approximate nearest neighbour index, like HNSW, that checks only a part of the collection.

Approximate means it can miss some of the true nearest neighbours, and most indexes have settings to trade speed for recall.

Beyond search, you need metadata filters, updates and deletes when documents change, and backups, like any other database.

If you already run Postgres, the pgvector extension may be enough to start, because it keeps vectors next to your other data and you don't add a new system to maintain.

Move to a dedicated vector database when your own measurements show you need it, for example for scale, filtering speed or operations, not because a tutorial used one.

Set the distance metric to the one your embedding model is designed for, usually cosine similarity or dot product.

## What breaks in production

- a deleted document whose chunks are still in the index and still show up in answers
- a filter applied after the nearest neighbour search on some setups, so a query returns 1 result instead of 5
- an index built with a different distance metric than the embedding model expects

## Try it

Run 20 real queries with exact search and with your approximate index, and check how many of the exact top 5 the index also returns.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.5 Embeddings](./05-05-embeddings.md) | Next: [5.7 Similarity search](./05-07-similarity-search.md)

Related: [C12 Postgres with pgvector vs a dedicated vector database](../../which-one-to-choose/12-postgres-with-pgvector-vs-a-dedicated-vector-database.md), [C13 pgvector vs Qdrant vs Pinecone](../../which-one-to-choose/13-pgvector-vs-qdrant-vs-pinecone.md), [U11 How a vector index (HNSW) finds neighbours fast](../../under-the-hood/11-how-a-vector-index-hnsw-finds-neighbours-fast.md)

Go deeper: [Vector databases](https://www.masterdexter.io/learn/retrieval-and-rag/vector-databases)
