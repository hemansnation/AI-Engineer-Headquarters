# 11.1 When to fine-tune

How to decide whether training a model is worth it, or whether a prompt, retrieval or a script solves the problem first.

[DIAGRAM: a decision path that starts at the problem and passes through a script, a prompt change, few-shot examples and retrieval, with fine-tuning at the end only when the same failure still shows up on a fixed eval set.]

Fine-tuning changes the model's weights with your own examples, so the model learns a behaviour, a format or a style that prompting doesn't give you reliably.

It doesn't give the model fresh knowledge it can cite, because facts that change every week belong in retrieval, where you can update a document and see which source an answer came from.

So before you fine-tune, check whether a normal script solves the problem without a model, and whether a better prompt, a few examples, structured output or RAG fixes the failure you see.

Fine-tuning makes sense when you have a fixed eval set, the base model keeps failing on the same kind of output, and you can collect clean examples of the correct behaviour, because the model learns your mistakes as well as your good answers.

It also makes sense when a large model does one narrow, high-volume task today and you want a small model to do it cheaper and faster.

Once you fine-tune, you own a model version, which means you retrain when the base model changes and you evaluate every new version before you release it.

[ADD: Himanshu's example of a request that came in as fine-tuning and was solved with a prompt, retrieval or a script]

## What breaks in production

- fine-tuning to add company knowledge, then the documents change and the model keeps answering from the old version
- training examples with inconsistent labels, so the model learns the inconsistency
- no eval run before training, so nobody can tell whether the tuned model is better than the base

## Try it

Write down the 3 most common failures of your current prompt, and for each one try a prompt change and a retrieval change before you collect any training data.

---

Part 1: Concepts > Changing the model | Last checked: December 2026

Previous: [10.5 Versioning data, prompts, indexes and models](../10-data-and-feedback/10-05-versioning-data-prompts-indexes-and-models.md) | Next: [11.2 LoRA in one picture](./11-02-lora-in-one-picture.md)

Related: [C1 RAG vs fine-tuning](../../which-one-to-choose/01-rag-vs-fine-tuning.md), [11.2 LoRA in one picture](./11-02-lora-in-one-picture.md), [7.7 Building an eval set](../07-evals/07-07-building-an-eval-set.md)

Go deeper: [When to fine-tune](https://www.masterdexter.io/learn/model-adaptation/when-to-fine-tune)
