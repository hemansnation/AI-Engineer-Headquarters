# P18 How Notion runs vector search

Source: [Notion blog, Two years of vector search at Notion](https://www.notion.com/blog/two-years-of-vector-search-at-notion)

How Notion grew the vector search behind Notion AI and cut its cost by re-embedding only what changed.

[DIAGRAM: page edits flowing through Kafka and batch jobs into chunking, a hash check per span that sends changed text to the embedding model and metadata-only changes straight to the vector database, and queries embedded on GPUs before search.]

## Problem

Notion AI Q&A, launched in November 2023, searches a user's workspace and connected tools by meaning, and the post says that about a month after launch the vector indexes were nearly full.

## What they built

1. an offline path where Spark batch jobs chunk documents, create embeddings and bulk-load them, and an online path where Kafka consumers process page edits in near real time
2. new sets of indexes added as generations, with an ID that decides where reads and writes go, instead of re-sharding the existing ones
3. a move to a serverless vector database, and later to turbopuffer, a search engine built on object storage
4. two hashes stored per span, one for text and one for metadata, so an edit re-embeds only the changed spans and a permission change updates metadata without embedding again
5. the embedding pipeline moved to Ray, with query embeddings served on GPUs

Notion reports that over 2 years it scaled vector search 10x while reducing costs by 90 percent, and that the hashing change alone cut data volume by 70%.

## What you can take from it

- store a hash for each chunk, so you only re-embed text that changed
- keep metadata like permissions updatable on its own, so a permission change doesn't trigger a re-embed
- plan how the index will grow before it fills up, because re-sharding a live vector database is costly

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P17 How Razorpay's multi-agent system finds the root cause of incidents](./17-how-razorpay-s-multi-agent-system-finds-the-root-cause-of-incidents.md) | Next: [P19 How Cursor indexes a codebase securely](./19-how-cursor-indexes-a-codebase-securely.md)

Related: [5.13 Keeping the index fresh](../concepts/05-retrieval-and-rag/05-13-keeping-the-index-fresh.md), [5.6 Vector databases](../concepts/05-retrieval-and-rag/05-06-vector-databases.md), [C13 pgvector vs Qdrant vs Pinecone](../which-one-to-choose/13-pgvector-vs-qdrant-vs-pinecone.md)

Go deeper: [Vector databases](https://www.masterdexter.io/learn/retrieval-and-rag/vector-databases)
