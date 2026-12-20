# 12.5 Retrieve, generate, verify

How to check a generated answer against its sources before the user sees it.

[DIAGRAM: a question going to retrieval, the retrieved chunks going to the model, the draft answer and its cited chunks going to a verifier, and the verifier either returning the answer with citations, regenerating once, or answering that the documents don't cover the question.]

A RAG answer can sound right and still say something the retrieved documents don't support, because the model fills gaps from its training data.

Retrieve, generate, verify adds a third step that checks the answer before it leaves your system.

1. retrieve the chunks for the question, with their document and section
2. generate an answer from those chunks only, with a citation for each claim
3. verify each claim against the chunk it cites, with code for checks like whether the citation points to a real chunk, and an LLM judge or a smaller model for whether the chunk supports the claim
4. when a claim fails, remove it, regenerate once with the failure in the prompt, or say that the documents don't answer the question

The verify step adds latency and cost, so it fits answers where a wrong claim is expensive, like policy, legal or financial questions, and you can skip it for low-risk chat.

The verifier is also a model that can be wrong, so check it against human labels before you trust its pass rate.

## What breaks in production

- a verifier that checks the answer against all retrieved chunks instead of the cited one, so a wrong citation passes
- a threshold so strict that the system refuses most questions and users stop asking
- a verifier that was never compared with human labels

## Try it

Take 20 answers from your RAG system, mark by hand which claims the cited chunk supports, and compare that with what your verifier says.

---

Part 1: Concepts > Design patterns | Last checked: December 2026

Previous: [12.4 Tool registry and sandbox](./12-04-tool-registry-and-sandbox.md) | Next: [12.6 Router plus specialists](./12-06-router-plus-specialists.md)

Related: [5.12 Citations: showing where an answer came from](../05-retrieval-and-rag/05-12-citations-showing-where-an-answer-came-from.md), [7.6 Checking your LLM judge](../07-evals/07-06-checking-your-llm-judge.md), [5.15 Why RAG answers go wrong](../05-retrieval-and-rag/05-15-why-rag-answers-go-wrong.md)

Go deeper: [RAG failure modes](https://www.masterdexter.io/learn/retrieval-and-rag/rag-failure-modes)
