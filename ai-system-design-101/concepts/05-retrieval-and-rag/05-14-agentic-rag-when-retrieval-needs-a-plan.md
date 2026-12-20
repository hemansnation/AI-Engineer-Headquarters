# 5.14 Agentic RAG: when retrieval needs a plan

When one search per question is not enough, and the model decides how to search.

[DIAGRAM: a fixed pipeline (question, one search, answer) next to an agent loop where the model chooses a source, searches, checks the results, searches again with a new query and then answers, with a step limit on the loop.]

In a fixed RAG pipeline, every question gets one search and one answer, whatever the question looks like.

Agentic RAG gives the model search as a tool, so it decides what to search, which source to use, whether the results are enough, and whether to search again with a different query.

This helps with questions that need a plan, for example comparing 2 contracts, answering a question that has 3 parts, or combining a document search with a database lookup.

But each extra step adds an LLM call, so cost and latency go up and vary from question to question, and the answers are harder to evaluate because the path changes every time.

Start with a fixed pipeline, measure which questions it fails on, and add the agent loop only for the kind of questions that need it.

Give the loop a limit on steps and on cost, and log each search the agent made, so you can see why it stopped.

## What breaks in production

- an agent that keeps searching with small variations of the same query until it hits the step limit
- an agent that stops after the first weak result and answers from it
- cost per question that varies widely because some questions trigger many searches

## Try it

Run your 10 hardest questions through your fixed pipeline, mark the ones that fail because they need more than one search, and use only those to decide on an agent loop.

---

Part 1: Concepts > Retrieval and RAG | Last checked: December 2026

Previous: [5.13 Keeping the index fresh](./05-13-keeping-the-index-fresh.md) | Next: [5.15 Why RAG answers go wrong](./05-15-why-rag-answers-go-wrong.md)

Related: [6.1 Agent: an LLM that decides its own next step](../06-agents-and-tools/06-01-agent-an-llm-that-decides-its-own-next-step.md), [6.10 Loop limits and agent cost](../06-agents-and-tools/06-10-loop-limits-and-agent-cost.md), [P9 How Uber improved RAG with agents](../../inside-real-ai-products/09-how-uber-improved-rag-with-agents.md)

Go deeper: [Agentic RAG](https://www.masterdexter.io/learn/retrieval-and-rag/agentic-rag)
