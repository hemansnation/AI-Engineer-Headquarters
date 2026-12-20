# C11 Chunk by size vs chunk by structure

Whether to cut documents every few hundred tokens or along their headings, sections and tables.

[DIAGRAM: The same document cut 2 ways: into equal blocks with overlap that cut through a table, and into sections that follow its headings with the table kept whole.]

Chunking by size splits text into pieces of a fixed number of tokens or characters, usually with a small overlap, without looking at what the text says.

Chunking by structure splits along the document's own boundaries, like headings, sections, paragraphs, list items or table rows, so each chunk holds one unit the author wrote.

Size-based chunking is simple and predictable but can cut a table or a definition in half, and structure-based chunking keeps related text together but needs a parser that can see the structure and gives you chunks of very different sizes.

## How they differ

| | By size | By structure |
|---|---|---|
| Needs | only plain text | a parser that keeps headings, sections and tables |
| Chunk sizes | even | uneven, may need splitting or merging |
| Risk | cuts through tables and sentences | very large sections or tiny fragments |

## Pick by size when

- the text has little structure, like transcripts, chat logs or plain text exports
- you need a baseline today and will test other options against real questions later

## Pick by structure when

- your documents have headings, numbered clauses or tables, like contracts, manuals and documentation sites
- answers usually sit inside one section and need its heading to make sense

## You can use both

Split by structure first, then split any section that is too long by size, and add the section heading to each piece so it still says what it is about.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C10 Agent memory vs RAG](./10-agent-memory-vs-rag.md) | Next: [C12 Postgres with pgvector vs a dedicated vector database](./12-postgres-with-pgvector-vs-a-dedicated-vector-database.md)

Related: [5.4 Chunking](../concepts/05-retrieval-and-rag/05-04-chunking.md), [5.3 Parsing documents: PDFs, tables and scans](../concepts/05-retrieval-and-rag/05-03-parsing-documents-pdfs-tables-and-scans.md), [7.8 Evaluating RAG: retrieval and answer separately](../concepts/07-evals/07-08-evaluating-rag-retrieval-and-answer-separately.md)

Go deeper: [Chunking strategies](https://www.masterdexter.io/learn/retrieval-and-rag/chunking-strategies)
