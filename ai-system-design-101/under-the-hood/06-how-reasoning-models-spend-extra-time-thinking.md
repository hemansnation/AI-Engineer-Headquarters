# U6 How reasoning models spend extra time thinking

What happens when a model works through a problem before it answers.

[DIAGRAM: a request going into a reasoning model, a block of reasoning tokens generated first and hidden or summarized, then the visible answer, with a meter showing both counted as output tokens.]

You are following one request to a reasoning model, a model trained to generate intermediate reasoning before its final answer.

## Step by step

1. you send the request, often with a setting for reasoning effort or a token budget for thinking, named differently by each provider
2. the model generates reasoning tokens first: it breaks the problem down, tries an approach, checks it and sometimes changes course
3. depending on the provider, these tokens are hidden, summarized or returned to you
4. with tools, the model can reason, call a tool, read the result and reason again before it answers
5. the model writes the final answer, based on all the reasoning before it
6. the usage report counts reasoning tokens as output tokens, which you pay for even when you don't see them

## Why it matters

The model does better on multi-step problems like math, code and planning by spending more tokens, so on each request you trade latency and cost for accuracy.

For a simple classification or extraction, a standard model or a low effort setting often does the job, so test both on your own examples before you pick one.

## What breaks in production

- a max token limit used up by reasoning, so the answer comes back cut off or empty
- a chat feature where users wait many seconds before the first visible word
- a bill that grows because every simple request runs at the highest effort setting

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U5 How the KV cache speeds up generation](./05-how-the-kv-cache-speeds-up-generation.md) | Next: [U7 How function calling works under the hood](./07-how-function-calling-works-under-the-hood.md)

Related: [C19 Reasoning model vs standard model](../which-one-to-choose/19-reasoning-model-vs-standard-model.md), [2.9 Choosing a model: large, small, reasoning, open-weight](../concepts/02-llm-calls/02-09-choosing-a-model-large-small-reasoning-open-weight.md), [U1 How an LLM picks the next token](./01-how-an-llm-picks-the-next-token.md)

Go deeper: [Reasoning models](https://www.masterdexter.io/learn/llm-fundamentals/reasoning-models)
