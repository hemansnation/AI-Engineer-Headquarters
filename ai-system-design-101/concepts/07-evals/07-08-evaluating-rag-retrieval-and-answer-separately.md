# 7.8 Evaluating RAG: retrieval and answer separately

Why you check the search step and the answer step on their own.

[DIAGRAM: a RAG request with two checkpoints: after retrieval, a check on whether the chunk that holds the answer is in the top results, and after generation, a check on whether the answer is supported by those chunks and answers the question.]

A RAG answer can be wrong for two different reasons: retrieval didn't find the chunk with the answer, or the model had the right chunk and still answered wrongly.

If you only grade the final answer, you can't tell which one happened, so you may spend a week changing the prompt when the real problem is chunking.

So check retrieval on its own: for each test question, mark which documents or chunks hold the answer, and measure how often at least one of them appears in the top results.

Then check the answer against the chunks it received: is every claim supported by them, and does it answer what was asked.

An answer that is supported but misses the question and an answer that adds facts not in the chunks are different failures with different fixes.

Retrieval checks can usually run in code once you have the labels, while the supported-claims check usually needs an LLM judge that you have compared with human labels.

## What breaks in production

- a wrong answer blamed on the model when the right chunk was never retrieved
- retrieval tested on questions written from the chunks themselves, so search looks better than it is on real questions
- an answer marked correct because it matches what the model already knew, though the retrieved chunks didn't support it

## Try it

Take 20 wrong answers from your traces, check whether the right chunk was retrieved for each, and split them into retrieval failures and answer failures.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.7 Building an eval set](./07-07-building-an-eval-set.md) | Next: [7.9 Evaluating agents step by step](./07-09-evaluating-agents-step-by-step.md)

Related: [5.15 Why RAG answers go wrong](../05-retrieval-and-rag/05-15-why-rag-answers-go-wrong.md), [5.9 Reranking](../05-retrieval-and-rag/05-09-reranking.md), [7.6 Checking your LLM judge](./07-06-checking-your-llm-judge.md)

Go deeper: [Evaluate RAG in two halves](https://www.masterdexter.io/learn/evals-and-reliability/evaluate-rag-in-two-halves)
