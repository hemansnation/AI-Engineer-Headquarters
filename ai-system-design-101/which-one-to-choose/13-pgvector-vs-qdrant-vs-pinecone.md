# C13 pgvector vs Qdrant vs Pinecone

Which of these 3 vector stores fits your team, your data and where it has to run.

[DIAGRAM: 3 boxes side by side: pgvector inside a Postgres server you run, Qdrant as an open-source server you run or as a managed cloud, and Pinecone as a managed service with an option to run its data plane in your own cloud account.]

pgvector is a Postgres extension, so vectors live in your Postgres tables and you query them with SQL.

Qdrant is an open-source vector database that you can self-host or use as a managed cloud, and its payload indexes let filters apply during the vector search itself instead of before or after it.

Pinecone is a managed vector database that handles the infrastructure for you, and its bring your own cloud (BYOC) option runs the data plane in your own AWS, GCP or Azure account while Pinecone operates it.

[ADD: Himanshu's example of the air-gapped build that ruled out managed vector services]

## How they differ

| | pgvector | Qdrant | Pinecone |
|---|---|---|---|
| Runs | wherever your Postgres runs | self-hosted or managed cloud | managed, or BYOC in your cloud account |
| Filtering | SQL WHERE | payload filters during search | metadata filters |
| Keyword plus vector | with Postgres full-text search | BM25 and sparse vectors with dense | dense, sparse and full-text fields |
| Who operates it | your Postgres team | you or Qdrant | Pinecone |

## Pick pgvector when

- you already run Postgres and want vectors next to your business data
- you need joins and transactions across vectors and other tables

## Pick Qdrant when

- you need an open-source database you can run on your own servers
- most of your queries combine vector search with heavy filtering

## Pick Pinecone when

- you don't want to run or scale a vector database yourself
- data has to stay in your own cloud account but you want the vendor to operate it, through BYOC, which connects to Pinecone's control plane and so isn't an air-gapped option

Sources: [pgvector README](https://github.com/pgvector/pgvector/blob/master/README.md), [Qdrant overview](https://qdrant.tech/documentation/concepts/overview/), [Pinecone indexing overview](https://docs.pinecone.io/guides/index-data/indexing-overview), [Pinecone BYOC](https://docs.pinecone.io/guides/production/bring-your-own-cloud)

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C12 Postgres with pgvector vs a dedicated vector database](./12-postgres-with-pgvector-vs-a-dedicated-vector-database.md) | Next: [C14 LangGraph vs CrewAI vs Microsoft Agent Framework](./14-langgraph-vs-crewai-vs-microsoft-agent-framework.md)

Related: [C12 Postgres with pgvector vs a dedicated vector database](./12-postgres-with-pgvector-vs-a-dedicated-vector-database.md), [5.6 Vector databases](../concepts/05-retrieval-and-rag/05-06-vector-databases.md), [P18 How Notion runs vector search](../inside-real-ai-products/18-how-notion-runs-vector-search.md)

Go deeper: [pgvector vs Qdrant vs Pinecone](https://www.masterdexter.io/learn/compare/pgvector-vs-qdrant-vs-pinecone)
