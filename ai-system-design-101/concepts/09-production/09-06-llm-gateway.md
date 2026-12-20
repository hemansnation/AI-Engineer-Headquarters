# 9.6 LLM gateway

One service that sits between your apps and every model provider.

[DIAGRAM: several internal apps calling one gateway that handles keys, rate limits, logging, cost tracking, PII checks, caching and routing, which then calls 2 hosted providers and a self-hosted model.]

When one app calls one provider, keeping the API key and retry logic inside that app is fine.

When 5 teams call 3 providers, every team builds its own retries, logging and key handling, and nobody can say how much the company spends on LLMs or which app sent customer data where.

An LLM gateway is one service that every app calls instead of calling providers directly.

It holds the provider keys, so each app gets its own internal key with its own limits.

It gives one API across providers, so switching a model becomes a config change instead of a code change in every app.

It records every call with the app, model, tokens, cost and latency, and it is the natural place for rate limits, PII checks, caching, routing and fallbacks.

The trade-off is that the gateway is now on the path of every request, so it needs its own monitoring and redundancy, because if it goes down, every AI feature goes down with it.

For a single app with one provider, a small shared client in your code may be all you need.

## What breaks in production

- a gateway with no redundancy that takes down every AI feature in one outage
- one team's batch job using up the shared rate limit while user-facing apps get errors
- the common API hides a provider feature that one app needs

## Try it

List every place in your code that calls a model provider directly, and check whether your logs can tell you how many tokens each one used last week.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.5 Model routing](./09-05-model-routing.md) | Next: [9.7 Fallback chain](./09-07-fallback-chain.md)

Related: [P8 How Uber's GenAI Gateway sits in front of every LLM call](../../inside-real-ai-products/08-how-uber-s-genai-gateway-sits-in-front-of-every-llm-call.md), [9.7 Fallback chain](./09-07-fallback-chain.md), [9.11 Cost monitoring](./09-11-cost-monitoring.md)

Go deeper: [Model routing and gateways](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways)
