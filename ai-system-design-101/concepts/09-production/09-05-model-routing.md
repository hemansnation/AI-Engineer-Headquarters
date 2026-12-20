# 9.5 Model routing

Sending each request to the cheapest model that handles it well.

[DIAGRAM: incoming requests going through a router that sends simple ones to a small model and hard ones to a large or reasoning model, with an eval set checking the quality of each route.]

Not every request needs your largest model, and paying large-model prices to answer "what are your opening hours" adds up.

A model router looks at each request and decides which model should answer it.

The simplest router is rules in your code, based on things like the task type, the user's plan or the input length, and for many apps that is enough.

A step further is a small classifier or a small model that labels each request as easy or hard before the main call.

Another way is a cascade, where a small model answers first and the request goes to a larger model only when a check on that answer fails, like a schema check or a test the answer must pass.

A router only helps when you can show that the cheaper route keeps quality, so run your eval set through each route and compare instead of assuming the small model is good enough.

The router adds its own latency and its own mistakes, so keep it much cheaper and faster than the calls it saves.

## What breaks in production

- a hard question routed to the small model, which answers it confidently and wrong
- a cascade where the check fails so often that you pay for both models on most requests
- routing rules that nobody revisits after a model upgrade

## Try it

Label 50 real requests as easy or hard by hand, run the easy ones on a smaller model, and compare the answers with your current model.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.4 Caching LLM responses](./09-04-caching-llm-responses.md) | Next: [9.6 LLM gateway](./09-06-llm-gateway.md)

Related: [U23 How a model router picks the cheapest model that works](../../under-the-hood/23-how-a-model-router-picks-the-cheapest-model-that-works.md), [12.6 Router plus specialists](../12-design-patterns/12-06-router-plus-specialists.md), [C20 Small model vs large model](../../which-one-to-choose/20-small-model-vs-large-model.md)

Go deeper: [Model routing and gateways](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways)
