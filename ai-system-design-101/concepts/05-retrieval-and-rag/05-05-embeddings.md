# 5.5 Embeddings

How text becomes a list of numbers that search can compare, and what that can and can't find.

[DIAGRAM: a chunk and a user question each going through the same embedding model into vectors, shown as points on a 2D map where chunks with similar meaning sit close together and the question lands near the chunk that answers it.]

An embedding model turns a piece of text into a vector, a list of numbers, so that texts with similar meaning end up close to each other.

In RAG you embed every chunk at ingest and the user's question at query time, and search finds the chunks whose vectors are closest to the question's vector.

Both must come from the same model, because vectors from different models live in different spaces and can't be compared.

When you choose a model, check that it supports your languages, how long an input it accepts, how many dimensions its vectors have, and how it performs on questions from your own domain.

Text longer than the model's input limit is usually truncated or rejected, depending upon the provider, so a chunk that is too long may be embedded only in part.

Similar meaning is not the same as an exact match, so embeddings often miss product codes, error ids and rare names, which is where keyword search helps.

Changing the embedding model means re-embedding every chunk, so plan it like a migration.

## What breaks in production

- chunks longer than the input limit, so the end of each chunk is never searchable
- a new embedding model used for questions while the index still holds old vectors
- a search for an exact part number that returns chunks about similar parts

## Try it

Take 20 real questions with the chunk that answers each, embed them, and check how often the right chunk is in the top 5.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.4 Chunking](./05-04-chunking.md) | Next: [5.6 Vector databases](./05-06-vector-databases.md)

Related: [U10 How an embedding turns text into numbers you can search](../../under-the-hood/10-how-an-embedding-turns-text-into-numbers-you-can-search.md), [5.6 Vector databases](./05-06-vector-databases.md), [5.8 Hybrid search](./05-08-hybrid-search.md)

Go deeper: [Embedding model selection](https://www.masterdexter.io/learn/retrieval-and-rag/embedding-model-selection)
