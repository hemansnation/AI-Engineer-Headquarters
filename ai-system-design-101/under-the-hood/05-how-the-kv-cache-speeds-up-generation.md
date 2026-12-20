# U5 How the KV cache speeds up generation

Why the model doesn't recompute your whole prompt for every new token.

[DIAGRAM: the prompt tokens computed once into key and value vectors stored for each layer in GPU memory, and each new token computing only its own key and value and attending to the stored ones.]

You are following one request inside an inference server, from the prompt through the first few generated tokens.

## Step by step

1. in every attention layer, each token produces a query, a key and a value vector
2. during prefill, the server computes keys and values for all prompt tokens in parallel and stores them in GPU memory, which is the KV cache
3. to generate the next token, the server computes the query, key and value for the newest token only
4. that query attends to all the stored keys and values, so earlier tokens are not computed again
5. the new token's key and value are added to the cache, and the loop continues
6. when the request ends, the server frees that memory or keeps a shared prefix for reuse, which prompt caching builds on

## Why it matters

Without this cache, every new token would recompute the keys and values for the whole sequence, so generation would slow down as the answer grows.

The cost is memory, because the cache grows with the length of each sequence and with the number of requests running at once, so on your own GPUs long prompts and large batches compete for the same space.

Serving engines like vLLM manage this memory in small blocks so more requests fit.

## What breaks in production

- a self-hosted model running out of GPU memory when a few users send very long prompts together
- throughput dropping as average prompt length grows, because fewer requests fit in the cache at once

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U4 How prompt caching saves money on repeated context](./04-how-prompt-caching-saves-money-on-repeated-context.md) | Next: [U6 How reasoning models spend extra time thinking](./06-how-reasoning-models-spend-extra-time-thinking.md)

Related: [U4 How prompt caching saves money on repeated context](./04-how-prompt-caching-saves-money-on-repeated-context.md), [C16 vLLM vs SGLang vs Ollama](../which-one-to-choose/16-vllm-vs-sglang-vs-ollama.md), [9.2 Latency: where the time goes](../concepts/09-production/09-02-latency-where-the-time-goes.md)

Go deeper: [KV cache](https://www.masterdexter.io/learn/ai-data-structures-and-algorithms/kv-cache)
