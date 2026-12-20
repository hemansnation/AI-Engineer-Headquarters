# 9.4 Caching LLM responses

When you can return a stored answer instead of calling the model again.

[DIAGRAM: a request checking an exact cache by hash, then a semantic cache by embedding similarity, and calling the model only on a miss, with the new answer written back to the cache.]

If many users ask the same thing, calling the model each time costs money and seconds for an answer you already have.

An exact cache stores the answer under a hash of the full input, including the prompt, the model name and its settings, and returns it only when all of them match.

That is simple and safe, but users rarely type the same words twice.

A semantic cache embeds the question and returns a stored answer when a past question is similar enough, so "how do I reset my password" and "forgot my password, what now" can share one answer.

The risk is in the similarity threshold, because 2 questions can look alike and need different answers, for example the refund rules for 2 different countries.

Cache only answers that don't depend on the user, the time or live data, and set an expiry so a cached answer doesn't outlive the document it came from.

This is different from prompt caching, where the provider reuses the processed start of your prompt and the model still writes a fresh answer.

## What breaks in production

- an answer with one user's account details served to another user
- a cached answer that still quotes the old policy after the document changed
- a loose threshold that matches questions with different meanings

## Try it

Log a week of real questions, group the exact and near duplicates, and count how many model calls a cache could have saved before you build one.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.3 Streaming in the user interface](./09-03-streaming-in-the-user-interface.md) | Next: [9.5 Model routing](./09-05-model-routing.md)

Related: [C26 Exact cache vs semantic cache](../../which-one-to-choose/26-exact-cache-vs-semantic-cache.md), [U22 How semantic caching matches similar questions](../../under-the-hood/22-how-semantic-caching-matches-similar-questions.md), [3.8 Prompt caching](../03-prompts-and-structured-output/03-08-prompt-caching.md)

Go deeper: [Semantic caching](https://www.masterdexter.io/learn/llmops/semantic-caching)
