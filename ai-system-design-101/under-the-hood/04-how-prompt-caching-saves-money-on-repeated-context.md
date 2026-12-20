# U4 How prompt caching saves money on repeated context

Why sending the same long prefix again can cost less and return faster.

[DIAGRAM: two requests that share the same system prompt, tools and document at the start, the first request computing and storing that prefix, and the second request matching it in the cache and computing only the new user question.]

You are following 2 requests that start with the same long prefix, for example a system prompt, tool definitions and a document, and differ only in the user's question at the end.

## Step by step

1. the provider processes the whole first prompt, which is the prefill step
2. the provider keeps the computed attention state for that prefix, the KV cache, for a short time
3. the second request starts with exactly the same tokens, so the provider finds the stored prefix and skips computing it
4. only the new part, the user's question, is processed before generation starts
5. the response reports how many input tokens came from the cache, and most providers bill those at a lower rate

## Why it matters

Caching only matches an exact prefix, so the order of your prompt decides whether you get the saving: stable content first, like the system prompt, tools and documents, and changing content last, like the user's message.

Some providers cache automatically, others need you to mark where the cacheable prefix ends, and entries expire after a short time, so check your provider's docs for the minimum length and the expiry.

## What breaks in production

- a timestamp or user name at the top of the system prompt, which changes the prefix on every request
- tool definitions sent in a different order on each call
- traffic so spread out that entries expire before anyone reuses them

## Try it

Log the cached token count from your provider's response for 1 day of traffic and check what share of your input tokens came from the cache.

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U3 How streaming sends an answer word by word](./03-how-streaming-sends-an-answer-word-by-word.md) | Next: [U5 How the KV cache speeds up generation](./05-how-the-kv-cache-speeds-up-generation.md)

Related: [3.8 Prompt caching](../concepts/03-prompts-and-structured-output/03-08-prompt-caching.md), [U5 How the KV cache speeds up generation](./05-how-the-kv-cache-speeds-up-generation.md), [2.8 Cost of one request, one user and one month](../concepts/02-llm-calls/02-08-cost-of-one-request-one-user-and-one-month.md)

Go deeper: [Prompt caching](https://www.masterdexter.io/learn/prompt-and-context-engineering/prompt-caching)
