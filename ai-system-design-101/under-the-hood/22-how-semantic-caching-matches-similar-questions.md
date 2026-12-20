# U22 How semantic caching matches similar questions

How a cache can return a saved answer for a question worded differently.

[DIAGRAM: a new question embedded and compared with cached question vectors, a match above the threshold returning the stored answer, and a miss going to the LLM and saving the new pair.]

You are following one question through a semantic cache placed in front of the LLM.

## Step by step

1. the question is normalized, for example trimmed and lowercased, and embedded
2. the cache searches stored question vectors, filtered by what must match exactly, like tenant, language, model and prompt version
3. it takes the closest stored question and its similarity score
4. if the score is above your threshold, it returns the stored answer without calling the LLM
5. if not, the request goes to the LLM as usual
6. the new question, its vector and the answer are saved with an expiry time

## Why it matters

A hit skips the whole LLM call, so it saves cost and latency, but only when many users ask the same thing in different words, like questions in a support FAQ.

The threshold is the risk, because if it is too low, 2 different questions like cancel my order and cancel my subscription share one answer.

## What breaks in production

- one user's personal answer returned to another user because the cache had no user or tenant scope
- a cached answer that stays after the policy or price it describes has changed
- a threshold never tested on pairs of questions that look similar but mean different things

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U21 How prompt injection hides in a web page or email](./21-how-prompt-injection-hides-in-a-web-page-or-email.md) | Next: [U23 How a model router picks the cheapest model that works](./23-how-a-model-router-picks-the-cheapest-model-that-works.md)

Related: [C26 Exact cache vs semantic cache](../which-one-to-choose/26-exact-cache-vs-semantic-cache.md), [9.4 Caching LLM responses](../concepts/09-production/09-04-caching-llm-responses.md), [13.3 Design a semantic cache](../concepts/13-interview-corner/13-03-design-a-semantic-cache.md)

Go deeper: [Semantic caching](https://www.masterdexter.io/learn/llmops/semantic-caching)
