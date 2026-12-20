# P20 How GitHub Copilot finds the right code

Source: [GitHub blog, GitHub Copilot gets smarter at finding your code: inside our new embedding model](https://github.blog/news-insights/product-news/copilot-new-embedding-model-vs-code/)

How GitHub trained a code embedding model on near-miss examples so retrieval returns the right function, not just a similar one.

[DIAGRAM: a developer question going to the new embedding model, which searches a smaller code index and returns the correct function at the top, next to a near-miss function with a similar name pushed lower.]

## Problem

Copilot chat and agent responses depend on finding the right code first, and the post says retrieval often returned near misses, code that looked related but didn't answer the question.

## What they built

1. a new embedding model for code and documentation, used for context retrieval in Copilot chat, agent, edit and ask modes in VS Code
2. contrastive training with InfoNCE loss, plus Matryoshka Representation Learning so one model supports several embedding sizes
3. hard negatives, code that looks correct but isn't, mined from public GitHub and internal repositories with help from LLMs
4. an evaluation suite covering natural language to code, code to natural language, code to code, and problem descriptions to code

GitHub reports a 37.6% lift in retrieval quality, about 2x higher embedding throughput and an index about 8x smaller in memory.

## What you can take from it

- build your retrieval eval from near misses, like functions with similar names, because easy cases hide the failures that matter
- measure retrieval separately from the final answer, so you know which part improved
- check index size and embedding speed along with quality, since they decide cost and latency on both client and server

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P19 How Cursor indexes a codebase securely](./19-how-cursor-indexes-a-codebase-securely.md) | Next: [P21 How GitHub Copilot's agentic memory works](./21-how-github-copilot-s-agentic-memory-works.md)

Related: [5.5 Embeddings](../concepts/05-retrieval-and-rag/05-05-embeddings.md), [U10 How an embedding turns text into numbers you can search](../under-the-hood/10-how-an-embedding-turns-text-into-numbers-you-can-search.md), [7.8 Evaluating RAG: retrieval and answer separately](../concepts/07-evals/07-08-evaluating-rag-retrieval-and-answer-separately.md)

Go deeper: [Embedding model selection](https://www.masterdexter.io/learn/retrieval-and-rag/embedding-model-selection)
