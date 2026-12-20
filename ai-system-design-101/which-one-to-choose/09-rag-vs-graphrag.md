# C9 RAG vs GraphRAG

Whether finding similar chunks is enough or your questions need the relationships between things.

[DIAGRAM: A vector index returning separate chunks for a question, beside a knowledge graph of people, companies and contracts connected by edges, where the answer comes from following several connections.]

Standard RAG finds chunks similar to the question and gives them to the model, which works when the answer sits in one chunk or a few.

GraphRAG builds a knowledge graph of entities and their relationships from your documents, often with an LLM doing the extraction, and retrieves by following those connections or by reading summaries of groups of related entities.

GraphRAG can answer questions that connect facts across many documents, but building and updating the graph costs LLM calls and engineering time, and every extraction error becomes a wrong edge in the graph.

If your data already sits in a database with its relationships, a SQL query may answer the question without a graph built by an LLM.

## How they differ

| | RAG | GraphRAG |
|---|---|---|
| Retrieves | similar chunks | entities, relationships and summaries |
| Good at | lookups answered by a passage | multi-hop and whole-corpus questions |
| Build cost | embed the chunks | extract entities and relations, often with an LLM |
| Updating | re-embed changed chunks | update nodes and edges, sometimes rebuild summaries |

## Pick RAG when

- most questions are lookups, like what the refund policy says
- your documents change often and the index must stay fresh

## Pick GraphRAG when

- questions connect entities across documents, like which suppliers are linked to contracts that expire this year
- users ask about themes across the whole corpus, like the main risks mentioned in all the reports

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C8 Keyword search (BM25) vs vector search vs hybrid](./08-keyword-search-bm25-vs-vector-search-vs-hybrid.md) | Next: [C10 Agent memory vs RAG](./10-agent-memory-vs-rag.md)

Related: [5.14 Agentic RAG: when retrieval needs a plan](../concepts/05-retrieval-and-rag/05-14-agentic-rag-when-retrieval-needs-a-plan.md), [C8 Keyword search (BM25) vs vector search vs hybrid](./08-keyword-search-bm25-vs-vector-search-vs-hybrid.md), [13.2 Design RAG over company documents](../concepts/13-interview-corner/13-02-design-rag-over-company-documents.md)

Go deeper: [GraphRAG](https://www.masterdexter.io/learn/retrieval-and-rag/graphrag)
