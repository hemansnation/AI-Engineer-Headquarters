# 5.13 Keeping the index fresh

How to keep the index in step with documents that are added, changed and deleted.

[DIAGRAM: a source folder with a new, an updated and a deleted document, an ingestion job comparing document ids and content hashes with the index, then adding new chunks, replacing old chunks and removing deleted ones.]

Your documents change after you index them, so the index needs to follow every new document, every update and every delete.

Store a document id and a content hash or modified time with every chunk, so an ingestion job can detect what changed since the last run.

For an updated document, delete all of its old chunks and add the new ones, because re-adding without deleting leaves 2 versions in the index and the model may quote the old one.

Deletes are the easiest to miss, since a file that is gone from the source sends no change, so compare the list of documents in the source with the list in the index.

Run the job on a schedule or on change events from the source, and alert when it fails, because a stale index looks fine until someone gets an old answer.

When you change the chunking or the embedding model, build a new index next to the old one, test it, and switch over, instead of changing the live index.

## What breaks in production

- a policy deleted from the source that the assistant still quotes
- an updated document with both old and new chunks in the index
- an ingestion job that failed for a week without anyone noticing

## Try it

Update one document and delete another in your source, run ingestion, and search for text from both to see what the index still returns.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.12 Citations: showing where an answer came from](./05-12-citations-showing-where-an-answer-came-from.md) | Next: [5.14 Agentic RAG: when retrieval needs a plan](./05-14-agentic-rag-when-retrieval-needs-a-plan.md)

Related: [10.1 Data pipeline for an AI app](../10-data-and-feedback/10-01-data-pipeline-for-an-ai-app.md), [10.5 Versioning data, prompts, indexes and models](../10-data-and-feedback/10-05-versioning-data-prompts-indexes-and-models.md), [5.2 RAG pipeline end to end: ingest and query](./05-02-rag-pipeline-end-to-end-ingest-and-query.md)

Go deeper: [Data pipelines](https://www.masterdexter.io/learn/data-for-ai/data-pipelines)
