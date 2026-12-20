# 3.8 Prompt caching

Reusing the processed start of a prompt across requests, so repeated context costs less and the answer starts sooner.

[DIAGRAM: 2 requests that share the same long prefix (system prompt, tools and a document), with the prefix read from the cache on the second request and only the new question processed.]

Many requests start with the same text, like a long system prompt, tool definitions or a large document, and only the last part, like the user's question, changes.

Prompt caching lets the provider store the processed form of that shared prefix and reuse it on the next request, so cached input tokens are billed at a lower rate and the response starts faster.

The cache matches on the exact prefix, so even one changed character, like a timestamp at the top of the system prompt, means a cache miss for everything after it.

So order your prompt from most stable to most changing: system prompt and tools first, then fixed documents, then chat history, then the new question.

Providers differ, since some cache automatically while others need you to mark where the cached part ends, some charge extra to write to the cache, and every cache expires after a period without use, so check your provider's docs for the minimum length, lifetime and pricing.

Prompt caching is different from caching responses, because the model still generates a new answer every time.

The usage data in each response shows how many input tokens came from the cache, so you can check that it works.

## What breaks in production

- a timestamp or a user ID at the start of the system prompt, so nothing ever gets cached
- tool definitions sent in a different order on each request, which breaks the prefix
- traffic too sparse to keep the cache warm, so you pay to write the cache and rarely read from it

## Try it

Check the cached token count in your API responses for one endpoint, and if it is 0, find what changes at the start of your prompt.

---

Part 1: Concepts > Prompts and structured output | Last checked: December 2026

Previous: [3.7 Prompt versioning](./03-07-prompt-versioning.md) | Next: [4.1 Context engineering: what goes into each call](../04-context-and-memory/04-01-context-engineering-what-goes-into-each-call.md)

Related: [U4 How prompt caching saves money on repeated context](../../under-the-hood/04-how-prompt-caching-saves-money-on-repeated-context.md), [9.4 Caching LLM responses](../09-production/09-04-caching-llm-responses.md), [2.8 Cost of one request, one user and one month](../02-llm-calls/02-08-cost-of-one-request-one-user-and-one-month.md)

Go deeper: [Prompt caching](https://www.masterdexter.io/learn/prompt-and-context-engineering/prompt-caching)
