# U23 How a model router picks the cheapest model that works

How a router sends each request to the cheapest model that can handle it.

[DIAGRAM: requests going into a router that scores each one, simple requests going to a small model, hard ones to a large model, and a check that sends weak small-model answers up to the large model.]

You are following one request through a router placed in front of 2 or more models with different cost and quality.

## Step by step

1. the request arrives with its task type, user tier and input length
2. rules handle the clear cases first, for example a known task type always goes to a known model
3. for the rest, a small classifier or a cheap LLM call predicts how hard the request is
4. the router picks the cheapest model whose expected quality is good enough for that difficulty
5. the chosen model answers
6. optionally, a check like validation or a judge sends a weak answer to a stronger model, which is called a cascade
7. the router logs the model, the cost and the outcome, so you can adjust the rules or retrain the classifier

## Why it matters

If much of your traffic is simple, sending it to a smaller model can cut cost without hurting those requests, but only your own eval set can show which requests a small model handles well.

A wrong route shows up as a quiet drop in quality, so you need traces and evals per model to notice it.

## What breaks in production

- a router trained on last month's traffic that misroutes a new kind of request
- escalation that triggers so often you pay for both models on most requests
- judging the router on cost alone while users keep retrying the small model's answers

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U22 How semantic caching matches similar questions](./22-how-semantic-caching-matches-similar-questions.md) | Next: [U24 How LoRA adapters are served on one base model](./24-how-lora-adapters-are-served-on-one-base-model.md)

Related: [9.5 Model routing](../concepts/09-production/09-05-model-routing.md), [12.6 Router plus specialists](../concepts/12-design-patterns/12-06-router-plus-specialists.md), [C20 Small model vs large model](../which-one-to-choose/20-small-model-vs-large-model.md)

Go deeper: [Model routing and gateways](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways)
