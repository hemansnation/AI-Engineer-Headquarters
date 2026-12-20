# 5.1 What is RAG?

What retrieval-augmented generation is, and when you need it.

[DIAGRAM: a user question going to a search over company documents, the top chunks added to the prompt, and the model writing an answer with links back to those chunks.]

RAG, retrieval-augmented generation, means your system searches your own data before the model answers, puts the most relevant pieces into the prompt, and asks the model to answer from them.

You need it because the model doesn't know your company's documents, your product data or anything that changed after its training, and it will still write a confident answer if you ask.

For example, an HR assistant asked about the leave policy should retrieve the current policy section and answer from it, with a link to that section, instead of answering from general knowledge about leave policies.

What this means is that a lot of RAG quality depends on retrieval, because if the right chunk never reaches the prompt, no model and no prompt can give the right answer.

Before building it, check whether you need it at all, because if users only need to find a document, a normal search box may solve the problem, and if your documents are small enough to fit in the context window, you can send them directly.

RAG makes sense when the data is too large for one request, changes often, or needs citations and access control.

## What breaks in production

- the model answers from its general knowledge when retrieval finds nothing, instead of saying it doesn't know
- retrieval returns an old version of a policy that was replaced last month
- no set of test questions, so nobody knows whether a change to the pipeline made answers better or worse

## Try it

Write 10 real questions your users ask and, next to each, the document and section that answers it, before you write any RAG code.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [4.6 Context budget: what to cut first](../04-context-and-memory/04-06-context-budget-what-to-cut-first.md) | Next: [5.2 RAG pipeline end to end: ingest and query](./05-02-rag-pipeline-end-to-end-ingest-and-query.md)

Related: [5.2 RAG pipeline end to end: ingest and query](./05-02-rag-pipeline-end-to-end-ingest-and-query.md), [C1 RAG vs fine-tuning](../../which-one-to-choose/01-rag-vs-fine-tuning.md), [C2 RAG vs long context](../../which-one-to-choose/02-rag-vs-long-context.md)

Go deeper: [Retrieval and RAG](https://www.masterdexter.io/learn/retrieval-and-rag)
