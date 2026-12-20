# 2.2 Tokens: what you pay for

What a token is, how input and output tokens are counted, and why they decide your bill and your latency.

[DIAGRAM: one sentence split into tokens of different lengths, with input tokens and output tokens counted separately on a bill.]

A token is a piece of text the model reads and writes, often part of a word, a short whole word or a punctuation mark, depending on the model's tokenizer.

For English text a token is a few characters on average, but code, numbers and many other languages often need more tokens for the same meaning.

Providers bill input and output tokens separately, and output tokens usually cost more per token.

Input tokens include everything you send, so the system prompt, chat history, retrieved documents and tool definitions all count, not only the user's question.

That is how a 10-word question can cost thousands of tokens when your app attaches a long prompt and 5 retrieved chunks to it.

Reasoning models also count their thinking as output tokens, even when you don't see that text.

Each model family has its own tokenizer, so count tokens with your provider's tokenizer or token-counting endpoint instead of estimating from word counts.

## What breaks in production

- a long system prompt and tool definitions sent on every request, many times larger than the user's question
- cost estimates based on word counts that are far off for code or for non-English users
- no limit on output length, so a model that rambles costs more and takes longer

## Try it

Count the tokens in each part of one real request (system prompt, history, retrieved text, tools and question) and see which part is the largest.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [2.1 What happens when you call an LLM API](./02-01-what-happens-when-you-call-an-llm-api.md) | Next: [2.3 Context window: what the model can see](./02-03-context-window-what-the-model-can-see.md)

Related: [2.8 Cost of one request, one user and one month](./02-08-cost-of-one-request-one-user-and-one-month.md), [2.3 Context window: what the model can see](./02-03-context-window-what-the-model-can-see.md), [3.8 Prompt caching](../03-prompts-and-structured-output/03-08-prompt-caching.md)

Go deeper: [Tokens and tokenization](https://www.masterdexter.io/learn/llm-fundamentals/tokens-and-tokenization)
