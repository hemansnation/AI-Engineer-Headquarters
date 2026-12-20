# C18 Open-weight vs closed models

Whether to build on a model whose weights you can download or one you can only reach through an API.

[DIAGRAM: An open-weight model file being downloaded and deployed to your own server and to a cloud host, next to a closed model reachable only through its provider's API.]

An open-weight model publishes its weights, so you can download it, run it where you want, fine-tune it and keep a fixed version for as long as you need, under the terms of its license.

A closed model is available only through its provider's API or products, so you get the provider's models without running anything, but you can't inspect, move or keep the weights.

Open weights are not the same as open source, because training data and code are often not released and licenses differ, so read the license before you build a product on one.

## How they differ

| | Open-weight | Closed |
|---|---|---|
| Access | download the weights | API only |
| Where it runs | anywhere you can host it, or through hosting providers | the provider's infrastructure or the cloud platforms it partners with |
| Fine-tuning | full control | only what the provider offers |
| Versions | you keep the exact version | the provider retires versions on its own schedule |

## Pick open-weight when

- data has to stay on your own infrastructure
- you want to fine-tune deeply or distil into a small model
- you need a model that won't change underneath you

## Pick closed when

- the best closed model passes your evals and the open-weight models you tested don't
- you don't have a team to host and upgrade models

## You can use both

Compare both on your own eval set before you decide, because a public benchmark score doesn't tell you how either one does on your task.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C17 Hosted API vs self-hosted model](./17-hosted-api-vs-self-hosted-model.md) | Next: [C19 Reasoning model vs standard model](./19-reasoning-model-vs-standard-model.md)

Related: [C17 Hosted API vs self-hosted model](./17-hosted-api-vs-self-hosted-model.md), [2.9 Choosing a model: large, small, reasoning, open-weight](../concepts/02-llm-calls/02-09-choosing-a-model-large-small-reasoning-open-weight.md), [7.1 Why benchmark scores don't tell you if your app works](../concepts/07-evals/07-01-why-benchmark-scores-don-t-tell-you-if-your-app-works.md)

Go deeper: [Model families](https://www.masterdexter.io/learn/llm-fundamentals/model-families)
