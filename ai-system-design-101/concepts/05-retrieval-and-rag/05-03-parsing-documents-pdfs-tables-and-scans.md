# 5.3 Parsing documents: PDFs, tables and scans

How to turn PDFs, tables and scanned pages into clean text before you chunk them.

[DIAGRAM: 3 inputs (a 2-column PDF, a table, a scanned page) going through text extraction, table conversion and OCR, each producing clean text with headings, next to a bad output where columns and table cells are mixed up.]

Before you can chunk a document, you need its text in the right order with its structure intact, and that is harder than it looks for PDFs.

A PDF stores characters at positions on a page, not paragraphs, so a simple text extractor can read a 2-column page straight across both columns, mix headers and footers into the body, and turn a table into a line of loose numbers.

Scanned PDFs and images have no text layer at all, so they need OCR, and a parser that skips them may return empty text without any error.

For tables, convert each one to a format that keeps the column headers with the values, like markdown or one line per row, so a chunk with a number still says what the number means.

Layout-aware parsers and vision-capable models can handle complex pages better, but they cost more and still make mistakes, so use them where simple extraction fails.

Whatever you use, open the parsed output next to the original document and read it, because parsing errors are invisible once the text is embedded.

## What breaks in production

- a 2-column page read across both columns, so sentences from different sections are joined
- a scanned contract that produced empty text, so it is never found in search
- a page header repeated in every chunk, which makes unrelated chunks look similar

## Try it

Parse the 5 hardest documents you have, like a scan, a long table and a 2-column report, and read the output side by side with the original.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.2 RAG pipeline end to end: ingest and query](./05-02-rag-pipeline-end-to-end-ingest-and-query.md) | Next: [5.4 Chunking](./05-04-chunking.md)

Related: [5.4 Chunking](./05-04-chunking.md), [2.10 Multimodal input: images, audio and PDFs](../02-llm-calls/02-10-multimodal-input-images-audio-and-pdfs.md), [U26 How a multimodal model reads an image or PDF](../../under-the-hood/26-how-a-multimodal-model-reads-an-image-or-pdf.md)

Go deeper: [Document parsing](https://www.masterdexter.io/learn/retrieval-and-rag/document-parsing)
