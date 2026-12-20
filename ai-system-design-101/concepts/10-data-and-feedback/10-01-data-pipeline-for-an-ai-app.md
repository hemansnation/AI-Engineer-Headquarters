# 10.1 Data pipeline for an AI app

How data gets from where it lives into a form your AI app can search and use.

[DIAGRAM: sources like documents, a database and support tickets flowing through extract, clean, parse, add metadata, chunk and embed, into the vector index and database, with a scheduler running the pipeline again on changes and deletes.]

A RAG system or an agent can only be as good as the data it can reach, and that data rarely sits in one clean place.

A data pipeline is the code that moves it: extract it from the sources, clean and parse it, add metadata like owner, date and permissions, chunk and embed it, and load it into the index and database your app reads from.

Run it as a repeatable job, not a one-time notebook, because documents change, new ones arrive and old ones get deleted.

Detect what changed since the last run and process only that, so you don't embed everything again every night and pay for it.

Deletes matter as much as updates, because a document removed from the source but still in the index keeps showing up in answers.

Carry the permissions from the source system with the data, so your app can filter by who is asking.

Check the output of every run, for example document counts, empty chunks and parse failures, so a broken parser doesn't quietly fill your index with bad text.

## What breaks in production

- a deleted document still appears in answers because the index never removed it
- a change in a source system's API makes the pipeline load 0 documents and nobody notices
- permissions are dropped during ingestion, so every user can retrieve every document

## Try it

Delete a test document from your source, run your pipeline, and check whether your app can still find it.

---

Part 1: Concepts > Data and feedback | Last checked: December 2026

Previous: [9.14 Scaling from 10 to 10000 users](../09-production/09-14-scaling-from-10-to-10000-users.md) | Next: [10.2 Collecting user feedback](./10-02-collecting-user-feedback.md)

Related: [5.13 Keeping the index fresh](../05-retrieval-and-rag/05-13-keeping-the-index-fresh.md), [5.3 Parsing documents: PDFs, tables and scans](../05-retrieval-and-rag/05-03-parsing-documents-pdfs-tables-and-scans.md), [10.5 Versioning data, prompts, indexes and models](./10-05-versioning-data-prompts-indexes-and-models.md)

Go deeper: [Data pipelines](https://www.masterdexter.io/learn/data-for-ai/data-pipelines)
