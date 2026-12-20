# C21 Full fine-tuning vs LoRA

Whether to update every weight of a model or train a small adapter on top of it.

[DIAGRAM: A full model with all its layers highlighted as trained, next to the same model frozen in grey with small adapter matrices attached to some layers and trained.]

Full fine-tuning updates every weight of the model, so training needs GPU memory for the model, its gradients and the optimizer state, and every fine-tuned version is a full copy of the model.

LoRA freezes the original weights and trains small low-rank matrices added to some layers, so training needs much less memory and each fine-tuned version is a small adapter file.

For adapting format, style or a narrow task, LoRA is the usual starting point, and full fine-tuning is worth its cost when LoRA falls short on your eval set and you have the data and GPUs to justify it.

QLoRA goes one step further by training LoRA adapters on top of a quantized base model, which lowers the memory needed again.

## How they differ

| | Full fine-tuning | LoRA |
|---|---|---|
| Weights trained | all of them | small adapter matrices |
| GPU memory | high | much lower |
| Output per version | a full model copy | a small adapter |
| Serving many versions | one deployment per model | many adapters on one base model |

## Pick full fine-tuning when

- you need a large change in the model, like a new domain, and LoRA results on your eval set fell short
- you have a lot of good training data and the GPU budget for it

## Pick LoRA when

- your GPUs are limited
- many customers or tasks each need their own version, served on one base model

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C20 Small model vs large model](./20-small-model-vs-large-model.md) | Next: [C22 Full precision vs quantized model](./22-full-precision-vs-quantized-model.md)

Related: [11.2 LoRA in one picture](../concepts/11-changing-the-model/11-02-lora-in-one-picture.md), [U24 How LoRA adapters are served on one base model](../under-the-hood/24-how-lora-adapters-are-served-on-one-base-model.md), [11.1 When to fine-tune](../concepts/11-changing-the-model/11-01-when-to-fine-tune.md)

Go deeper: [LoRA and QLoRA](https://www.masterdexter.io/learn/model-adaptation/lora-and-qlora)
