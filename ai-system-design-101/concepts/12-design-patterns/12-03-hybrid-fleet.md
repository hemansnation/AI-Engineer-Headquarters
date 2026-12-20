# 12.3 Hybrid fleet

How to run several models in one product, each for the requests it suits.

[DIAGRAM: a router splitting traffic into simple, general, sensitive and narrow high-volume requests, sending them to a cache or small model, a hosted API, a self-hosted model inside your network and a small fine-tuned model, all behind one gateway.]

Choosing a hosted API or an open-weight model for the whole product is usually the wrong question, because your requests are not all the same.

A hosted API alone can break your privacy rules for sensitive data and costs more than needed for simple requests, while self-hosting alone can fall short on hard general tasks and leaves you paying for GPUs sized for peak traffic.

A hybrid fleet asks which model fits each request instead.

1. sample a week of real requests and group them into 3 or 4 buckets
2. map each bucket to a route: a cache or small model for simple requests, a hosted API for general and complex ones, a self-hosted model for sensitive data, and a small fine-tuned model for a narrow high-volume task
3. add a router that picks the route for each request, and evaluate it like any other component
4. put a gateway in front, so the application doesn't need to know which model answered
5. track evals, cost and quality per route, with a fallback inside each tier

Start with the largest bucket and route only that one first.

## What breaks in production

- a router that isn't sure about a request with sensitive data and sends it to the external API, when the safe default is the self-hosted model
- a fallback that crosses the privacy boundary when the self-hosted model is down
- self-hosted GPUs sized for peak traffic that cost more than the API calls they replaced

## Try it

Label 100 recent requests by bucket and check whether one bucket is large enough to route on its own.

---

Part 1: Concepts > Design patterns | Last checked: December 2026

Previous: [12.2 Exact values pattern](./12-02-exact-values-pattern.md) | Next: [12.4 Tool registry and sandbox](./12-04-tool-registry-and-sandbox.md)

Related: [9.5 Model routing](../09-production/09-05-model-routing.md), [C17 Hosted API vs self-hosted model](../../which-one-to-choose/17-hosted-api-vs-self-hosted-model.md), [12.6 Router plus specialists](./12-06-router-plus-specialists.md)

Go deeper: [Hybrid fleet](https://www.masterdexter.io/learn/ai-system-design/patterns/hybrid-fleet)
