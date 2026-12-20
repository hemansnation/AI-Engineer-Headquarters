# 9.2 Latency: where the time goes

Which parts of a request make an AI app feel slow, and which one to fix first.

[DIAGRAM: a timeline bar for one request split into your code, retrieval, reranking, waiting at the provider, time to first token and token generation, with generation as the longest piece.]

When a user says your AI app is slow, the time is spread across several steps, and you can't fix it until you measure each one.

A typical request spends time in your own code, in retrieval and reranking, waiting at the provider, reading the input, and then generating the output one token at a time.

For the model call, 2 numbers matter most: time to first token, which is how long the user waits before anything appears, and generation time, which grows with every output token.

That is why a long answer is slow even on a fast model, and why asking for a shorter output or using a smaller model often helps more than optimizing your own code.

Long prompts also add to time to first token, so a large context sent on every call costs you seconds as well as money.

Agents multiply all of this, because every step in the loop is another full model call, and 5 calls in a row take roughly 5 times as long as one.

Steps that don't depend on each other, like 2 separate retrieval calls, can run in parallel.

## What breaks in production

- the average latency looks fine while the slowest 5 percent of requests take many times longer
- a reranker added for quality that nobody timed, so every request got slower
- an agent that makes 8 sequential model calls for a task that needs 2

## Try it

Add timing to each step of one request in your app, run 50 real requests, and compare the p95 of each step instead of the average.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.1 Notebook to production checklist](./09-01-notebook-to-production-checklist.md) | Next: [9.3 Streaming in the user interface](./09-03-streaming-in-the-user-interface.md)

Related: [9.3 Streaming in the user interface](./09-03-streaming-in-the-user-interface.md), [13.5 Reduce latency for a chat assistant](../13-interview-corner/13-05-reduce-latency-for-a-chat-assistant.md), [U5 How the KV cache speeds up generation](../../under-the-hood/05-how-the-kv-cache-speeds-up-generation.md)

Go deeper: [Latency and streaming](https://www.masterdexter.io/learn/llmops/latency-and-streaming)
