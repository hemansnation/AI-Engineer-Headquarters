# 5.2 RAG pipeline end to end: ingest and query

The 2 pipelines of a RAG system, what each step does, and how they meet at the index.

[DIAGRAM: 2 rows sharing one vector index in the middle: the ingest row (load, parse, chunk, embed, store) on top and the query row (question, rewrite, embed, search, rerank, prompt, answer) below.]

A RAG system is 2 pipelines that share one index.

The ingest pipeline runs when documents are added or changed:

1. load the files from their source
2. parse them into clean text with their structure
3. split the text into chunks
4. embed each chunk
5. store each vector with its document name, section, page and permissions

The query pipeline runs on every question:

1. take the question, and rewrite it if it depends on chat history
2. embed it with the same embedding model used at ingest
3. search the index with the user's filters and permissions
4. rerank the results and keep the best few chunks
5. build the prompt and generate an answer with citations

Both pipelines must use the same embedding model and version, because vectors from 2 different models can't be compared.

Log the output of each step for every request, so when an answer is wrong you can see whether the problem started in parsing, retrieval or generation.

## What breaks in production

- ingest switched to a new embedding model while the query side still uses the old one, so search returns unrelated chunks
- some files fail to parse during ingest and nobody notices because the job reports success
- no logs between steps, so every wrong answer gets blamed on the prompt

## Try it

Run one real question through your pipeline and print what each step produced, from the parsed text to the final prompt.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.1 What is RAG?](./05-01-what-is-rag.md) | Next: [5.3 Parsing documents: PDFs, tables and scans](./05-03-parsing-documents-pdfs-tables-and-scans.md)

Related: [5.3 Parsing documents: PDFs, tables and scans](./05-03-parsing-documents-pdfs-tables-and-scans.md), [5.15 Why RAG answers go wrong](./05-15-why-rag-answers-go-wrong.md), [13.2 Design RAG over company documents](../13-interview-corner/13-02-design-rag-over-company-documents.md)

Go deeper: [Retrieval and RAG](https://www.masterdexter.io/learn/retrieval-and-rag)
