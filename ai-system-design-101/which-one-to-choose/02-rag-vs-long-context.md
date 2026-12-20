# C2 RAG vs long context

Whether to search for the right pieces of your data or put whole documents in the prompt.

[DIAGRAM: One path where a retriever picks 5 chunks from a large document set and sends them to the model, and a second path where whole documents go straight into a large context window.]

RAG searches your documents and sends only the pieces that look relevant, so each request carries a small and focused context.

Long context means you put whole documents into the prompt and let the model find what it needs, which works because many current models accept very large inputs.

Long context removes the retrieval step and its failures, but you pay for every token on every request, and a model can still miss a detail that sits deep inside a long input.

## How they differ

| | RAG | Long context |
|---|---|---|
| What is sent | a few retrieved chunks | whole documents |
| Cost and latency per request | lower | grows with document size |
| Failure you debug | retrieval missed the right chunk | the model missed a detail in a long prompt |
| Data size | any size of corpus | must fit in the context window |

## Pick RAG when

- your data is larger than a context window, or grows every day
- many users ask many questions over the same corpus, so tokens per request add up
- each user may only see some of the documents

## Pick long context when

- the input is one contract, one report or one small codebase that fits in the window
- questions need the whole document at once, like comparing sections or summarizing it
- the same long document is reused across requests, so prompt caching can cut the repeated cost (check your provider's docs)

## You can use both

You can retrieve the few documents that matter and then send each of them whole instead of small chunks, which keeps the context small without cutting a document into pieces.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C1 RAG vs fine-tuning](./01-rag-vs-fine-tuning.md) | Next: [C3 Prompt engineering vs context engineering](./03-prompt-engineering-vs-context-engineering.md)

Related: [2.3 Context window: what the model can see](../concepts/02-llm-calls/02-03-context-window-what-the-model-can-see.md), [4.6 Context budget: what to cut first](../concepts/04-context-and-memory/04-06-context-budget-what-to-cut-first.md), [3.8 Prompt caching](../concepts/03-prompts-and-structured-output/03-08-prompt-caching.md)

Go deeper: [Long context vs retrieval](https://www.masterdexter.io/learn/prompt-and-context-engineering/long-context-vs-retrieval)
