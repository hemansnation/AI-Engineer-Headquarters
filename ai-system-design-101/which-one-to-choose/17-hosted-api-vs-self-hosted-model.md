# C17 Hosted API vs self-hosted model

Whether to call a provider's model over an API or run an open-weight model on your own infrastructure.

[DIAGRAM: An app sending requests over the internet to a provider's API, next to an app sending requests to a serving engine on GPUs inside its own network.]

A hosted API is a model you call over the internet from a provider, which runs the GPUs, scaling and upgrades and charges you per token.

A self-hosted model is an open-weight model you run on your own GPUs or cloud account with a serving engine, so you control the model version, where data goes and how it scales.

Self-hosting moves the cost from tokens to GPUs and engineers, so it pays off only when you have steady volume or a requirement that a hosted API can't meet.

## How they differ

| | Hosted API | Self-hosted |
|---|---|---|
| Cost shape | per token | per GPU hour, used or idle |
| Data location | the provider's infrastructure, check their terms and regions | your infrastructure |
| Model choice | the provider's models | open-weight models |
| Operations | the provider | your team: serving, scaling, monitoring and upgrades |

## Pick a hosted API when

- you are starting out and don't know your traffic yet
- your task needs a model that is only available through an API
- your team has no one to run GPUs and serving

## Pick self-hosting when

- data can't leave your network because of a contract or regulation
- your volume is steady and high enough that GPU cost is lower than token cost by your own calculation
- you need to serve a fine-tuned open-weight model or keep one exact model version

## You can use both

A router or gateway can send complex requests to a hosted API and high-volume simple requests to a self-hosted model, which is the hybrid fleet pattern.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C16 vLLM vs SGLang vs Ollama](./16-vllm-vs-sglang-vs-ollama.md) | Next: [C18 Open-weight vs closed models](./18-open-weight-vs-closed-models.md)

Related: [C16 vLLM vs SGLang vs Ollama](./16-vllm-vs-sglang-vs-ollama.md), [C18 Open-weight vs closed models](./18-open-weight-vs-closed-models.md), [12.3 Hybrid fleet](../concepts/12-design-patterns/12-03-hybrid-fleet.md)

Go deeper: [Hosted vs self-hosted LLMs](https://www.masterdexter.io/learn/compare/hosted-vs-self-hosted-llms)
