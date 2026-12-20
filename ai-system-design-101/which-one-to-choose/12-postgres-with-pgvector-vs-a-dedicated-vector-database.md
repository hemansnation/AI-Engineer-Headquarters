# C12 Postgres with pgvector vs a dedicated vector database

Whether to store embeddings in the database you already run or add a system built only for vector search.

[DIAGRAM: An app talking to one Postgres instance that holds both business tables and an embeddings column, next to an app talking to Postgres for business data and a separate vector database that has to be kept in sync with it.]

pgvector is a Postgres extension that adds a vector type, distance operators and approximate indexes (HNSW and IVFFlat), so embeddings sit in the same tables as the rest of your data.

A dedicated vector database is a separate system built for vector search, with its own storage, indexes, filtering and scaling, which you run yourself or use as a managed service.

With pgvector you get SQL joins, transactions and your existing backups, and with a dedicated database you get a system tuned for vector workloads, at the cost of another service to sync, secure and monitor.

With an approximate index a strict filter can return fewer rows than you asked for, and the pgvector README explains iterative index scans and other ways to handle this, so test filtered queries early.

## How they differ

| | Postgres with pgvector | Dedicated vector database |
|---|---|---|
| Systems to run | one | two, kept in sync |
| Filters and joins | SQL WHERE and JOIN with your data | the database's own filter syntax |
| Transactions with business data | yes | no, the data lives in another system |
| Tuning for vector scale | Postgres settings and index parameters | built into the product |

## Pick pgvector when

- you already run Postgres well and your vector count and query load are moderate, which you confirm by loading a realistic sample
- your filters depend on business data that lives in Postgres, like tenant, permissions or status

## Pick a dedicated vector database when

- vector search is a large share of your load and you don't want it competing with transactional queries
- you measured filtered search on your data with pgvector and it didn't meet your latency or recall target
- you want scaling and index operations handled by the product instead of your Postgres team

Sources: [pgvector README](https://github.com/pgvector/pgvector/blob/master/README.md)

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C11 Chunk by size vs chunk by structure](./11-chunk-by-size-vs-chunk-by-structure.md) | Next: [C13 pgvector vs Qdrant vs Pinecone](./13-pgvector-vs-qdrant-vs-pinecone.md)

Related: [5.6 Vector databases](../concepts/05-retrieval-and-rag/05-06-vector-databases.md), [U11 How a vector index (HNSW) finds neighbours fast](../under-the-hood/11-how-a-vector-index-hnsw-finds-neighbours-fast.md), [C13 pgvector vs Qdrant vs Pinecone](./13-pgvector-vs-qdrant-vs-pinecone.md)

Go deeper: [Vector databases](https://www.masterdexter.io/learn/retrieval-and-rag/vector-databases)
