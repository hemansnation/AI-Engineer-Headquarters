# P2 How contextual retrieval improves RAG

Source: [Anthropic, Introducing Contextual Retrieval](https://anthropic.com/news/contextual-retrieval)

How adding a short piece of document context to each chunk before indexing helps search find the right chunk.

[DIAGRAM: a full document and one of its chunks going into an LLM that writes a short context, the context joined to the chunk, the result going into both an embedding index and a BM25 index, and a reranker picking the top 20 chunks at query time.]

## Problem

A chunk loses its document's context when it is embedded on its own.

Anthropic's example is a chunk that says "The company's revenue grew by 3% over the previous quarter", which doesn't say which company or which quarter, so search can't match it to a question that names either.

## What they built

1. for every chunk, Claude 3 Haiku gets the whole document and the chunk and writes a short context that places the chunk in the document, usually 50 to 100 tokens
2. that context is added in front of the chunk
3. the result is embedded (contextual embeddings) and also indexed for BM25 keyword search (contextual BM25)
4. prompt caching loads the document once for all of its chunks
5. at query time, the top 150 chunks are reranked and the top 20 go to the model

Anthropic reports that contextual embeddings cut the top-20 retrieval failure rate by 35%, adding contextual BM25 took that to 49%, and adding reranking took it to 67%.

## What you can take from it

- check first whether your knowledge base fits in the prompt, since Anthropic suggests skipping RAG below 200,000 tokens
- measure retrieval on your own questions before and after, because Anthropic saw different gains with different embedding models
- plan for one extra LLM call per chunk every time you re-index

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P1 How Anthropic built a multi-agent research system](./01-how-anthropic-built-a-multi-agent-research-system.md) | Next: [P3 How Anthropic thinks about context for agents](./03-how-anthropic-thinks-about-context-for-agents.md)

Related: [5.4 Chunking](../concepts/05-retrieval-and-rag/05-04-chunking.md), [5.8 Hybrid search](../concepts/05-retrieval-and-rag/05-08-hybrid-search.md), [5.9 Reranking](../concepts/05-retrieval-and-rag/05-09-reranking.md)

Go deeper: [Chunking strategies](https://www.masterdexter.io/learn/retrieval-and-rag/chunking-strategies)
