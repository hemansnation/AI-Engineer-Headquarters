# U24 How LoRA adapters are served on one base model

How one server runs many fine-tuned versions of a model without loading a full copy of each.

[DIAGRAM: one base model in GPU memory, several small LoRA adapters loaded next to it, a batch of requests each tagged with an adapter name, and each request using the shared base weights plus its own adapter.]

You are following a batch of requests from different customers, each with its own LoRA adapter on the same base model.

## Step by step

1. the base model's weights are loaded once into GPU memory
2. each LoRA adapter is a pair of small low-rank matrices for each adapted layer, a small fraction of the base model's size
3. each request names the adapter it needs, for example through a model name the server maps to that adapter
4. the server loads that adapter into GPU memory if it isn't there, and keeps recently used adapters loaded
5. requests for different adapters run in the same batch through the shared base weights
6. at each adapted layer, the server adds that request's adapter output to the base output, using kernels built for mixed batches
7. generation continues as usual, and each request gets the behavior of its own fine-tune

## Why it matters

Merging every adapter into its own full model would need a full copy of the weights per customer, while adapters on a shared base let many fine-tunes run on one deployment.

The cost is a small extra computation at each adapted layer and a limit on how many adapters fit in GPU memory at once, which servers like vLLM let you configure.

## What breaks in production

- an adapter trained on a different version of the base model, which can load but gives poor output
- many rarely used adapters being swapped in and out, causing latency spikes
- an adapter whose rank is higher than the server's configured maximum, so it fails to load

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U23 How a model router picks the cheapest model that works](./23-how-a-model-router-picks-the-cheapest-model-that-works.md) | Next: [U25 How speculative decoding makes generation faster](./25-how-speculative-decoding-makes-generation-faster.md)

Related: [11.2 LoRA in one picture](../concepts/11-changing-the-model/11-02-lora-in-one-picture.md), [C21 Full fine-tuning vs LoRA](../which-one-to-choose/21-full-fine-tuning-vs-lora.md), [C16 vLLM vs SGLang vs Ollama](../which-one-to-choose/16-vllm-vs-sglang-vs-ollama.md)

Go deeper: [Serving adapters](https://www.masterdexter.io/learn/model-adaptation/serving-adapters)
