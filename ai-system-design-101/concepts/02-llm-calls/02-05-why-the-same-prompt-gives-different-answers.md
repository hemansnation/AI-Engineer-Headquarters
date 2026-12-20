# 2.5 Why the same prompt gives different answers

Where the variation comes from, and how to design for it instead of fighting it.

[DIAGRAM: the same prompt sent 3 times to a model and giving 3 slightly different answers, with the sources of variation labelled: sampling, model version, changed context and server-side computation.]

The same prompt can give different answers because the model samples each token from probabilities, so any temperature above 0 allows a different choice at some step, and one different token changes everything after it.

Even at temperature 0 outputs can differ, because small floating-point differences in how the provider batches and computes requests on its hardware can change which token comes out on top.

Other changes come from your side, like a model alias that now points to a newer version, a different set of retrieved documents, or chat history in a different order.

So don't build a system that depends on getting the exact same text twice.

Instead, pin the model version, keep temperature low where you need consistency, ask for structured output you can validate, and test each question with several runs instead of one.

When an exact value matters, like a price or an account number, get it from your database or your code and let the model only phrase the answer around it.

## What breaks in production

- a test that passes on one run and fails on the next, so the team stops trusting the eval
- a model alias updated by the provider, so answers change overnight with no change on your side
- an agent that takes a different path through its tools on each run of the same task, so a bug is hard to reproduce

## Try it

Run 5 of your real questions 5 times each and count how many give answers that differ in meaning, not only in wording.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [2.4 Temperature and sampling](./02-04-temperature-and-sampling.md) | Next: [2.6 Streaming responses](./02-06-streaming-responses.md)

Related: [2.4 Temperature and sampling](./02-04-temperature-and-sampling.md), [12.2 Exact values pattern](../12-design-patterns/12-02-exact-values-pattern.md), [7.4 Pass or fail checks](../07-evals/07-04-pass-or-fail-checks.md)

Go deeper: [Nondeterminism](https://www.masterdexter.io/learn/llm-fundamentals/nondeterminism)
