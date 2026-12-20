# P9 How Uber improved RAG with agents

Source: [Uber Engineering blog, Enhanced agentic RAG for Genie](https://www.uber.com/blog/enhanced-agentic-rag/)

How Uber improved its on-call copilot's answers on policy documents by fixing document processing and adding agent steps around retrieval.

[DIAGRAM: an ingest path with a Google Docs loader, tables turned into markdown and chunks enriched with summaries, FAQs and keywords, and a query path with a query optimizer, a source identifier, vector plus BM25 retrieval, a post-processor and the answer LLM, with an LLM judge scoring answers against expert references.]

## Problem

Genie is Uber's internal on-call copilot that answers questions in Slack from internal documentation.

On a golden set of 100+ questions over 40+ security and privacy policy documents, answers were often incomplete or inaccurate, because similarity search pulled irrelevant chunks and PDF loaders broke large tables.

## What they built

1. source documents moved from PDF to Google Docs with a custom loader, and an LLM turning tables into markdown that stays whole in one chunk
2. chunks enriched with document summaries, FAQs and keywords
3. a query optimizer that rewrites unclear questions and splits complex ones
4. a source identifier that narrows the search to the likely policy documents
5. vector search plus BM25, then a post-processor that removes duplicates and orders chunks as they appear in the document
6. an LLM judge scoring answers 0 to 5 against expert reference answers, which Uber says cut evaluation time from weeks to minutes

Uber reports a relative 27% increase in acceptable answers and a relative 60% reduction in incorrect advice.

## What you can take from it

- check how your parser handles your largest tables before you tune retrieval
- add agent steps around retrieval only where you can measure their effect on your golden set
- have domain experts write reference answers once, so an LLM judge can rerun the whole set after every change

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P8 How Uber's GenAI Gateway sits in front of every LLM call](./08-how-uber-s-genai-gateway-sits-in-front-of-every-llm-call.md) | Next: [P10 How Uber built its legal redlining agent for contract negotiations](./10-how-uber-built-its-redlining-agent.md)

Related: [5.14 Agentic RAG: when retrieval needs a plan](../concepts/05-retrieval-and-rag/05-14-agentic-rag-when-retrieval-needs-a-plan.md), [5.3 Parsing documents: PDFs, tables and scans](../concepts/05-retrieval-and-rag/05-03-parsing-documents-pdfs-tables-and-scans.md), [5.8 Hybrid search](../concepts/05-retrieval-and-rag/05-08-hybrid-search.md)

Go deeper: [Agentic RAG](https://www.masterdexter.io/learn/retrieval-and-rag/agentic-rag)
