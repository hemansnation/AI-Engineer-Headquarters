# C26 Exact cache vs semantic cache

Whether to reuse an answer only for the identical request or also for a question that means the same thing.

[DIAGRAM: 2 questions with different wording reaching a cache: the exact cache misses on the second one, and the semantic cache embeds it, finds the first question above a similarity threshold and returns its stored answer.]

An exact cache stores a response under a key made from the exact request, like a hash of the prompt and settings, and returns it only when the same request arrives again.

A semantic cache stores the embedding of each question and returns a cached answer when a new question is close enough in meaning, like "how do I reset my password" and "forgot my password, what now".

An exact cache never answers a different question, and a semantic cache gets more hits but can return a wrong answer when 2 questions look similar but need different answers.

Never share cached answers across users when an answer holds one user's data.

## How they differ

| | Exact cache | Semantic cache |
|---|---|---|
| Matches | the identical request | similar meaning above a threshold |
| Hit rate | lower | higher |
| Wrong-answer risk | only stale data | similar questions that need different answers |
| Extra parts | a key-value store | an embedding model, a vector index and a threshold to tune |

## Pick an exact cache when

- the same request repeats exactly, like batch jobs, retries or fixed prompts
- the answer must match the exact input every time

## Pick a semantic cache when

- many users ask the same few questions in different words, like FAQ support
- the answer doesn't depend on who is asking

## You can use both

Check the exact cache first because it is cheap and safe, and fall back to the semantic cache only on a miss.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C25 Offline evals vs online evals](./25-offline-evals-vs-online-evals.md) | Next: [C27 Real-time vs batch inference](./27-real-time-vs-batch-inference.md)

Related: [9.4 Caching LLM responses](../concepts/09-production/09-04-caching-llm-responses.md), [U22 How semantic caching matches similar questions](../under-the-hood/22-how-semantic-caching-matches-similar-questions.md), [13.3 Design a semantic cache](../concepts/13-interview-corner/13-03-design-a-semantic-cache.md)

Go deeper: [Semantic caching](https://www.masterdexter.io/learn/llmops/semantic-caching)
