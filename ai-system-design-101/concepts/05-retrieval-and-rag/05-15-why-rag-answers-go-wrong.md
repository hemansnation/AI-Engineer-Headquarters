# 5.15 Why RAG answers go wrong

Where a wrong RAG answer comes from, and the order to check the steps in.

[DIAGRAM: the RAG pipeline from ingest to answer with a failure point marked at each step (missing document, split chunk, missed retrieval, chunk cut by reranking or budget, model ignoring the chunk, outdated version).]

When a RAG answer is wrong, the cause can be in any step before the model, so changing the prompt first often fixes nothing.

Check the steps in this order:

1. ingest: the document is in the index and its text was parsed correctly
2. chunking: the answer is not split across 2 chunks or separated from its heading
3. retrieval: the chunk that holds the answer is in the search results
4. ranking and budget: that chunk survived reranking and was not cut to fit the context
5. generation: the model used the chunk instead of its general knowledge and read it correctly
6. freshness: the chunk comes from the current version of the document

Most of these checks need a trace of the request with the retrieved chunks, their scores and the final prompt, because without it you are guessing.

Fix the earliest step that failed, since a later step can't recover what an earlier one lost.

[ADD: Himanshu's example of a wrong RAG answer from a build and the step that caused it]

## What breaks in production

- changing the prompt or the model when the right chunk was never retrieved
- judging only the final answer, so retrieval problems stay invisible
- traces that don't record which chunks were sent, so nobody can reproduce the failure

## Try it

Take 5 wrong answers from your system and, for each, write down the first step in the list above where it went wrong.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.14 Agentic RAG: when retrieval needs a plan](./05-14-agentic-rag-when-retrieval-needs-a-plan.md) | Next: [6.1 Agent: an LLM that decides its own next step](../06-agents-and-tools/06-01-agent-an-llm-that-decides-its-own-next-step.md)

Related: [7.8 Evaluating RAG: retrieval and answer separately](../07-evals/07-08-evaluating-rag-retrieval-and-answer-separately.md), [7.3 Reading traces to find failures](../07-evals/07-03-reading-traces-to-find-failures.md), [5.2 RAG pipeline end to end: ingest and query](./05-02-rag-pipeline-end-to-end-ingest-and-query.md)

Go deeper: [RAG failure modes](https://www.masterdexter.io/learn/retrieval-and-rag/rag-failure-modes)
