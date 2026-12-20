# 11.2 LoRA in one picture

How LoRA trains a small add-on to a model instead of changing all of its weights.

[DIAGRAM: a large frozen weight matrix with 2 small trainable matrices beside it, their product added to the frozen layer's output, and the small matrices saved as a separate adapter file next to the base model.]

Full fine-tuning updates every weight in the model, which needs a lot of GPU memory and gives you a full copy of the model for every version you train.

LoRA, short for low-rank adaptation, keeps the original weights frozen and trains 2 small matrices next to selected layers, such as the attention projections.

The product of these 2 matrices is a low-rank update that is added to the frozen layer's output, so the model behaves differently while the base weights stay the same.

Because only the small matrices train, you need much less memory, and the result is an adapter file that is a small fraction of the model's size.

The rank is the main setting you choose, and a higher rank gives the adapter more capacity to learn while also making it larger.

QLoRA applies the same idea on top of a base model loaded in 4-bit precision, which lowers memory further so a larger model fits on a smaller GPU.

Since the base model is shared, you can serve many adapters, for example one per customer or per task, on one copy of the base model.

## What breaks in production

- an adapter loaded on a different version of the base model than the one it was trained on, which gives wrong behaviour
- a rank and learning rate copied from a tutorial and never compared on your own eval set
- an adapter that improves the target task and gets worse at tasks you didn't test

## Try it

Train 2 adapters with different ranks on the same small dataset and compare them on the same eval set before you pick one.

---

Part 1: Concepts > Changing the model | Last checked: December 2026

Previous: [11.1 When to fine-tune](./11-01-when-to-fine-tune.md) | Next: [11.3 Quantization](./11-03-quantization.md)

Related: [C21 Full fine-tuning vs LoRA](../../which-one-to-choose/21-full-fine-tuning-vs-lora.md), [U24 How LoRA adapters are served on one base model](../../under-the-hood/24-how-lora-adapters-are-served-on-one-base-model.md), [11.3 Quantization](./11-03-quantization.md)

Go deeper: [LoRA and QLoRA](https://www.masterdexter.io/learn/model-adaptation/lora-and-qlora)
