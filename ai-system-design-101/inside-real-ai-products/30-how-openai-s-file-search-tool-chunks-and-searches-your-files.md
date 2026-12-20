# P30 How OpenAI's file search tool chunks and searches your files

Source: OpenAI API docs, [File search](https://developers.openai.com/api/docs/guides/tools-file-search) and [Retrieval](https://developers.openai.com/api/docs/guides/retrieval)

What OpenAI's documentation says its hosted file search tool does with your files, from chunking to citations, as an API tool and not a description of ChatGPT itself.

[DIAGRAM: a file uploaded into a vector store, split into 800-token chunks with 400 tokens of overlap and embedded, then a Responses API request where the model calls file search, which runs semantic and keyword search and returns chunks that come back as file citations in the answer.]

## Problem

A RAG pipeline needs chunking, an embedding store, a search method and citations, and file search is a tool OpenAI hosts that makes these choices for you, with settings you can change.

## What they built

According to the docs:

1. you upload a file and add it to a vector store, which chunks, embeds and indexes it
2. by default each file is split into chunks of 800 tokens with 400 tokens of overlap, and you can change both within documented limits
3. you add the `file_search` tool with your vector store IDs to a Responses API request, and the model decides when to search
4. search combines semantic and keyword matching, and you can set the weight of each
5. you can cap results with `max_num_results` from 1 to 50 and filter by attributes you attach to files
6. the answer comes back with file citations naming the files it used

The docs say the older Assistants API was sunset on August 26 2026 and point new work to the Responses API.

## What you can take from it

- start from a documented default like 800 and 400, then test other chunk sizes on your own questions
- try a hosted tool first when your documents are ordinary files and you don't need control over every step
- attach attributes like category to files when you add them, so you can filter by them later

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P29 How Stripe built agents for financial compliance](./29-how-stripe-built-agents-for-financial-compliance.md)

Related: [5.4 Chunking](../concepts/05-retrieval-and-rag/05-04-chunking.md), [5.2 RAG pipeline end to end: ingest and query](../concepts/05-retrieval-and-rag/05-02-rag-pipeline-end-to-end-ingest-and-query.md), [5.12 Citations: showing where an answer came from](../concepts/05-retrieval-and-rag/05-12-citations-showing-where-an-answer-came-from.md)

Go deeper: [Chunking strategies](https://www.masterdexter.io/learn/retrieval-and-rag/chunking-strategies)
