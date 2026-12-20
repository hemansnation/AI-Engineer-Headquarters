# U11 How a vector index (HNSW) finds neighbours fast

How a vector database finds the closest vectors without comparing your query to every one.

[DIAGRAM: a layered graph with a few nodes on the top layer and every node on the bottom layer, a query entering at the top, hopping to closer nodes, and dropping down a layer each time it can't get any closer.]

HNSW (Hierarchical Navigable Small World) is a graph index used by many vector databases, and you are following one query through it.

## Step by step

1. at insert time, each vector gets a random top layer, so upper layers hold few vectors and the bottom layer holds all of them
2. on every layer it belongs to, each vector is linked to a small number of near neighbours, set by a parameter often called `M`
3. a query starts from an entry point on the top layer
4. on each layer it hops to whichever linked neighbour is closer to the query, and when none is closer it drops a layer
5. on the bottom layer it keeps a list of the best candidates, sized by a parameter often called `ef_search`, and explores around them
6. it returns the top k vectors from that list

## Why it matters

The search visits a small part of the graph, so it stays fast on millions of vectors, but it is approximate and can miss a true nearest neighbour.

Raising `ef_search` or `M` improves recall but costs time and memory, so you tune them by measuring recall against an exact search on a sample of your own queries.

## What breaks in production

- a metadata filter applied after the search, so most of the top k get filtered out and the user gets few or no results
- recall or speed getting worse after many deletes and updates in some databases, until the index is rebuilt or optimized

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U10 How an embedding turns text into numbers you can search](./10-how-an-embedding-turns-text-into-numbers-you-can-search.md) | Next: [U12 How a reranker reorders search results](./12-how-a-reranker-reorders-search-results.md)

Related: [5.6 Vector databases](../concepts/05-retrieval-and-rag/05-06-vector-databases.md), [5.7 Similarity search](../concepts/05-retrieval-and-rag/05-07-similarity-search.md), [C13 pgvector vs Qdrant vs Pinecone](../which-one-to-choose/13-pgvector-vs-qdrant-vs-pinecone.md)

Go deeper: [Vector index internals](https://www.masterdexter.io/learn/retrieval-and-rag/vector-index-internals)
