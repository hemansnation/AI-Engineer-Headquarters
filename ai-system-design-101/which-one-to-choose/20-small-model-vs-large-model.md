# C20 Small model vs large model

How to decide how big a model your task needs.

[DIAGRAM: A small model and a large model receiving the same eval set, with a pass rate, cost and latency shown under each.]

A large model has more parameters and usually does better on hard and open-ended tasks, at a higher cost and latency per request.

A small model is cheaper and faster, can run on less hardware, and often does well on narrow tasks, especially with good prompts or fine-tuning.

So run the smallest model you think could work on your eval set, and move up only for the cases where it fails.

## How they differ

| | Small model | Large model |
|---|---|---|
| Cost and latency | lower | higher |
| Hard reasoning | weaker | stronger |
| Narrow, repeated tasks | often enough, more so after fine-tuning | works, often more than you need |
| Hosting | can run on one GPU or a device | needs larger GPUs or an API |

## Pick a small model when

- the task is classification, extraction, routing or short rewrites
- volume is high or latency is tight
- it has to run on a device or on limited on-prem hardware

## Pick a large model when

- the task is open-ended, involves long documents or needs complex reasoning
- the small model fails your evals and fine-tuning it isn't worth the effort
- volume is low and the quality of each answer matters more than its cost

## You can use both

Send most traffic to a small model and only the hard cases to a large one, or use the large model to create training data for a small one, which is distillation.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C19 Reasoning model vs standard model](./19-reasoning-model-vs-standard-model.md) | Next: [C21 Full fine-tuning vs LoRA](./21-full-fine-tuning-vs-lora.md)

Related: [2.9 Choosing a model: large, small, reasoning, open-weight](../concepts/02-llm-calls/02-09-choosing-a-model-large-small-reasoning-open-weight.md), [11.4 Distillation](../concepts/11-changing-the-model/11-04-distillation.md), [U23 How a model router picks the cheapest model that works](../under-the-hood/23-how-a-model-router-picks-the-cheapest-model-that-works.md)

Go deeper: [Choosing a model](https://www.masterdexter.io/learn/llm-fundamentals/choosing-a-model)
