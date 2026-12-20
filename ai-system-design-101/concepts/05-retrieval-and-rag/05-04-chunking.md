# 5.4 Chunking

How you split documents into pieces that search can find and a model can read.

[DIAGRAM: one long document cut into numbered chunks with a small overlap between neighbours, each chunk going through the embedding model into the vector database with its document name, section and page attached.]

A RAG system doesn't search whole documents, it searches chunks, which are smaller pieces of each document stored with their own embedding.

So the chunk is the unit your system can find, and also the unit the model reads when it writes the answer.

If a chunk is too large, it covers many ideas, its embedding gets vague, and it fills the context with text the model doesn't need.

If a chunk is too small, the answer gets split across pieces and the model gets a sentence without the heading or the table that explains it.

A simple starting point is a fixed size with a small overlap, for example a few hundred tokens per chunk, so a sentence cut at the boundary still appears whole in one of the two chunks.

When your documents have structure, like headings, sections and tables, splitting along that structure usually keeps related text together better than a fixed size.

Store the document name, section and page with every chunk, because you need them later for citations and filters.

## What breaks in production

- a table split across 2 chunks, so neither chunk can answer a question about it
- a chunk that lost its heading, so it says "this must be renewed every year" without saying what needs renewing
- one chunk size picked on day 1 and never tested against real questions

## Try it

Take 10 real questions about your documents, run retrieval with 2 different chunk sizes, and check which one returns the chunk that holds the answer more often.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.3 Parsing documents: PDFs, tables and scans](./05-03-parsing-documents-pdfs-tables-and-scans.md) | Next: [5.5 Embeddings](./05-05-embeddings.md)

Related: [C11 Chunk by size vs chunk by structure](../../which-one-to-choose/11-chunk-by-size-vs-chunk-by-structure.md), [7.8 Evaluating RAG: retrieval and answer separately](../07-evals/07-08-evaluating-rag-retrieval-and-answer-separately.md)

Go deeper: [Chunking strategies](https://www.masterdexter.io/learn/retrieval-and-rag/chunking-strategies)
