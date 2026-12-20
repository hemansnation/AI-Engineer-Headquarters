# 2.3 Context window: what the model can see

The limit on how much text the model can take in one call, and why fitting inside it is not the same as using it well.

[DIAGRAM: a fixed-size box labelled context window, filled with system prompt, chat history, retrieved documents and tool results, with space reserved at the end for the model's output.]

The context window is the maximum number of tokens a model can handle in one call, and for most providers it counts your input and the model's output together.

Everything the model knows about your user and your task during that call has to be inside it, because the model doesn't remember earlier calls.

Windows have grown large, and some models now accept hundreds of thousands of tokens or more, so check your provider's docs for the exact limit of the model you use.

Fitting inside the window doesn't mean the model will use every detail correctly, and models can miss information that sits in the middle of a long context.

A long context also costs more and takes longer, because you pay for and process every input token on every call.

So treat the window as a budget: put in what the task needs, keep the important instructions and facts easy to find, and leave space for the answer.

## What breaks in production

- a long chat that silently drops early messages, so the model forgets the user's first instruction
- a request that fails because a large document plus the history goes over the limit
- a whole document set pasted in because it fits, with no check on whether answers are better than retrieving only the relevant parts

## Try it

Log the token count of every request for a day and check how close your largest requests come to the model's limit.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [2.2 Tokens: what you pay for](./02-02-tokens-what-you-pay-for.md) | Next: [2.4 Temperature and sampling](./02-04-temperature-and-sampling.md)

Related: [4.6 Context budget: what to cut first](../04-context-and-memory/04-06-context-budget-what-to-cut-first.md), [C2 RAG vs long context](../../which-one-to-choose/02-rag-vs-long-context.md), [4.1 Context engineering: what goes into each call](../04-context-and-memory/04-01-context-engineering-what-goes-into-each-call.md)

Go deeper: [Context windows](https://www.masterdexter.io/learn/llm-fundamentals/context-windows)
