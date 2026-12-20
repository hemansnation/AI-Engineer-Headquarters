# 13.5 Reduce latency for a chat assistant

A short answer frame for a chat assistant that feels slow, starting from where the time goes.

[DIAGRAM: a timeline of one request split into gateway, cache, guardrails, query rewriting, retrieval, reranking, time to first token, generation and output checks, with the stages before the model highlighted.]

1. clarify: is the problem time to first token, total time or both, is the slow p95 driven by a few long requests or by all of them, and is the model behind an API or self-hosted
2. measure: trace requests and time every stage, because several sequential steps before the model can add seconds before the first token
3. levers: stream tokens to the UI, cache frequent answers, use small models for routing, rewriting and guardrails, run retrieval and independent tool calls in parallel, shorten the prompt, move slow checks off the critical path, and serve from a region near your users
4. trade-offs: output checks must work on a partial stream or run after it, parallel calls add concurrent load, smaller models and less context can lower quality, and checks moved off the critical path find problems after the user has seen the answer
5. evaluate: rerun your evals after each change and keep only the changes that hold quality
6. split the two numbers: time to first token depends mostly on the steps before the model and the prompt length, while total time depends on output length and tokens per second

If you self-host, batching settings and speculative decoding are further options.

## What breaks in production

- streaming added while an output guardrail still waits for the full answer, so the user sees nothing faster
- only average latency tracked, so the slow p95 requests stay hidden
- a smaller model swapped in for speed without rerunning evals

## Try it

Trace 20 slow requests and write down how long each stage took before the first token.

---

Part 1: Concepts > Interview corner | Last checked: December 2026

Previous: [13.4 Cut an LLM bill in half](./13-04-cut-an-llm-bill-in-half.md) | Next: [13.6 Design a customer support agent](./13-06-design-a-customer-support-agent.md)

Related: [9.2 Latency: where the time goes](../09-production/09-02-latency-where-the-time-goes.md), [9.3 Streaming in the user interface](../09-production/09-03-streaming-in-the-user-interface.md), [U25 How speculative decoding makes generation faster](../../under-the-hood/25-how-speculative-decoding-makes-generation-faster.md)

Go deeper: [Reduce chat latency](https://www.masterdexter.io/learn/career-and-interviews/questions/reduce-chat-latency)
