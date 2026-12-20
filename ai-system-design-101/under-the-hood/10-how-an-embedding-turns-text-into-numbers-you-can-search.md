# U10 How an embedding turns text into numbers you can search

What an embedding model does to a sentence, and why similar meanings end up close together.

[DIAGRAM: 2 sentences with similar meaning and 1 unrelated sentence going through an embedding model, coming out as vectors, and drawn as points where the similar pair sits close and the third sits far away.]

You are following one chunk of text at ingest time and one user question at query time, both going through the same embedding model.

## Step by step

1. the text is split into tokens with the embedding model's own tokenizer
2. a transformer reads the tokens together, so each token's vector reflects its context
3. the token vectors are pooled into one vector, for example by averaging them
4. the vector has a fixed size set by the model, usually hundreds to a few thousand numbers, and is often normalized to length 1
5. you store the chunk's vector in the vector database with its text and metadata
6. at query time, the question goes through the same model, and search compares the vectors with cosine similarity or dot product

## Why it matters

The model was trained so that texts with similar meaning get vectors pointing in similar directions, which is why a question can find a chunk that uses different words.

But similar is not the same as relevant or correct, and exact identifiers like product codes or error numbers often match better with keyword search.

## What breaks in production

- switching embedding models without re-embedding the whole index, so old and new vectors can't be compared
- text longer than the model's input limit being cut off before it is embedded
- a model that expects different prefixes or settings for queries and documents, used without them

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U9 How the A2A protocol lets agents talk to other agents](./09-how-the-a2a-protocol-lets-agents-talk-to-other-agents.md) | Next: [U11 How a vector index (HNSW) finds neighbours fast](./11-how-a-vector-index-hnsw-finds-neighbours-fast.md)

Related: [5.5 Embeddings](../concepts/05-retrieval-and-rag/05-05-embeddings.md), [U11 How a vector index (HNSW) finds neighbours fast](./11-how-a-vector-index-hnsw-finds-neighbours-fast.md), [C8 Keyword search (BM25) vs vector search vs hybrid](../which-one-to-choose/08-keyword-search-bm25-vs-vector-search-vs-hybrid.md)

Go deeper: [Embedding model selection](https://www.masterdexter.io/learn/retrieval-and-rag/embedding-model-selection)
