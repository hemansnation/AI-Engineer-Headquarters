# 2.9 Choosing a model: large, small, reasoning, open-weight

How to pick a model for a task with a test on your own data instead of a leaderboard.

[DIAGRAM: one eval set run against 4 kinds of model (large, small, reasoning and open-weight), with pass rate, latency and cost per request shown for each.]

Large models handle harder and more open-ended tasks, but they are slower and cost more per token.

Small models are faster and cheaper, and they often do well on narrow tasks like classification, extraction or routing.

Reasoning models spend extra tokens thinking before they answer, which helps on multi-step problems like planning, math or debugging, and adds latency and cost on simple requests.

Open-weight models can be run on your own infrastructure or through a hosting provider, which helps when data can't leave your environment or you need full control, but on your own infrastructure you also own the serving, scaling and upgrades.

So pick with a test on your task, not with a leaderboard.

Build a small eval set of real examples with pass or fail checks, for example 30 to 50, run 2 or 3 candidate models on it, and compare pass rate, latency and cost per request.

Choose the smallest model that passes your checks, and use a larger one only for the cases that fail, for example with a router that sends hard requests to it.

Run the same eval again whenever a provider releases or retires a model, because the right choice changes over time.

## What breaks in production

- the largest model used for every request, including simple ones a small model passes
- a model picked from a benchmark that looks nothing like your task
- a model version retired by the provider, with no eval ready to test the replacement

## Try it

Run your 20 most common requests through a smaller model than the one you use now and count how many still pass your checks.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [2.8 Cost of one request, one user and one month](./02-08-cost-of-one-request-one-user-and-one-month.md) | Next: [2.10 Multimodal input: images, audio and PDFs](./02-10-multimodal-input-images-audio-and-pdfs.md)

Related: [C20 Small model vs large model](../../which-one-to-choose/20-small-model-vs-large-model.md), [C19 Reasoning model vs standard model](../../which-one-to-choose/19-reasoning-model-vs-standard-model.md), [C18 Open-weight vs closed models](../../which-one-to-choose/18-open-weight-vs-closed-models.md)

Go deeper: [Choosing a model](https://www.masterdexter.io/learn/llm-fundamentals/choosing-a-model)
