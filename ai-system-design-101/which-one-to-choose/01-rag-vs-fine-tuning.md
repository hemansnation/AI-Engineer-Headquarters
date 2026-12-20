# C1 RAG vs fine-tuning

Whether your problem is missing knowledge or wrong behaviour, and which fix matches it.

[DIAGRAM: On the left, a question goes to a retriever that pulls chunks from your documents into the prompt of an unchanged model, and on the right, training examples change the model's weights before any question arrives.]

RAG keeps the model as it is and, on every request, retrieves the relevant pieces of your documents and puts them in the prompt, so the model answers from text it can see.

Fine-tuning trains the model further on your own examples, so it changes how the model behaves, like its output format, its tone or the way it handles a narrow task.

So the first question is what is wrong: if the model doesn't know your facts, that is a knowledge problem, and if it knows enough but answers in the wrong shape, that is a behaviour problem.

Before either, check whether a clear prompt with a few examples already solves it, because it is the cheapest change to try.

## How they differ

| | RAG | Fine-tuning |
|---|---|---|
| What it changes | what the model sees on each request | the model's weights |
| Updating facts | re-index the changed documents | train again |
| Citations | can point to the retrieved source | no source to point to |
| Upfront work | parsing, chunking and an index | a labelled dataset and training runs |

## Pick RAG when

- the answer depends on facts in your documents that change over time
- users need to see where an answer came from
- different users are allowed to see different documents

## Pick fine-tuning when

- prompting with good examples still doesn't give you the format or style you need
- the task is narrow and repeated, and you want a smaller model to do it well
- you have a set of good input and output examples that look like your real traffic

## You can use both

A fine-tuned model can follow your output format and tone while RAG gives it the facts for each request, so the two fix different problems in the same system.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [U26 How a multimodal model reads an image or PDF](../under-the-hood/26-how-a-multimodal-model-reads-an-image-or-pdf.md) | Next: [C2 RAG vs long context](./02-rag-vs-long-context.md)

Related: [11.1 When to fine-tune](../concepts/11-changing-the-model/11-01-when-to-fine-tune.md), [5.1 What is RAG?](../concepts/05-retrieval-and-rag/05-01-what-is-rag.md), [C2 RAG vs long context](./02-rag-vs-long-context.md)

Go deeper: [RAG vs fine-tuning](https://www.masterdexter.io/learn/compare/rag-vs-fine-tuning)
