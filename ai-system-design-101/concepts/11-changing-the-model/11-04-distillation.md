# 11.4 Distillation

How a small model learns one task from a large model's answers, so you can run that task cheaper and faster.

[DIAGRAM: a large teacher model answering a set of real inputs, the answers filtered by checks and stored as a dataset, and a small student model trained on that dataset and compared with the teacher on an eval set.]

Distillation trains a small model, the student, to copy what a large model, the teacher, does on your task.

In LLM apps the common version is simple: you run the teacher on many real inputs, keep the answers that pass your checks, and fine-tune the student on those input and answer pairs.

The student doesn't become as capable as the teacher in general, but on one narrow task with consistent inputs it can come close at a lower cost and latency.

That is why distillation fits high-volume tasks like classification, extraction or routing, where you send the same kind of prompt many times a day.

Filtering the teacher's answers matters, because the student learns the teacher's mistakes as faithfully as its correct answers.

Before you start, read the teacher provider's terms, since some providers restrict using their outputs to train other models.

## What breaks in production

- a student trained on unfiltered teacher answers, so it copies the teacher's errors
- production inputs drift away from the training inputs and the student's quality drops, but only the teacher was ever evaluated
- a task distilled into a model when a rule or a regular classifier already handled it

## Try it

Take one high-volume prompt in your app, collect a few hundred teacher answers that pass your checks, and test whether a small model fine-tuned on them matches the teacher on your eval set.

---

Part 1: Concepts > Changing the model | Last checked: December 2026

Previous: [11.3 Quantization](./11-03-quantization.md) | Next: [12.1 AI system design patterns map](../12-design-patterns/12-01-ai-system-design-patterns-map.md)

Related: [C20 Small model vs large model](../../which-one-to-choose/20-small-model-vs-large-model.md), [11.1 When to fine-tune](./11-01-when-to-fine-tune.md), [10.4 Synthetic data](../10-data-and-feedback/10-04-synthetic-data.md)

Go deeper: [Distillation](https://www.masterdexter.io/learn/model-adaptation/distillation)
