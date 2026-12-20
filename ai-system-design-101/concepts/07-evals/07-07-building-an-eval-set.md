# 7.7 Building an eval set

How to collect the inputs you test every change against.

[DIAGRAM: three sources feeding one eval set (sampled production traces, failures found while reading traces, a few hand-written edge cases), each item stored with its input, the context it needs and the checks that apply.]

An eval set is a fixed list of inputs you run through your app after every change, with what a correct output must do for each one.

The best source is your own traffic, so sample real requests from your traces, including ones that failed, because they show how your users ask.

Add every failure you find and fix, so the same bug can't come back without a check failing.

Add a few hand-written cases for situations that are rare but important, like a request you must refuse, an empty search result or a question in another language.

Before you have users, you can write questions yourself or generate them with a model, but replace them with real ones once traffic arrives, because generated questions are usually cleaner than what users type.

For each item, store the input, the context it needs and the pass or fail checks that apply, instead of one exact expected answer, because a correct answer can be worded in many ways.

Start with a size you can read, for example 50 cases, and version the set so you can compare today's results with last month's.

## What breaks in production

- an eval set of easy questions, so every version passes nearly everything
- exact-match expected answers that fail correct answers written in different words
- a set that never changes while your users move on to new topics

## Try it

Pull 50 real requests from your traces, add the 10 worst failures you have seen, and save them as version 1 of your eval set.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.6 Checking your LLM judge](./07-06-checking-your-llm-judge.md) | Next: [7.8 Evaluating RAG: retrieval and answer separately](./07-08-evaluating-rag-retrieval-and-answer-separately.md)

Related: [7.3 Reading traces to find failures](./07-03-reading-traces-to-find-failures.md), [10.4 Synthetic data](../10-data-and-feedback/10-04-synthetic-data.md), [10.3 Data flywheel](../10-data-and-feedback/10-03-data-flywheel.md)

Go deeper: [Build an eval set from production](https://www.masterdexter.io/learn/evals-and-reliability/eval-set-from-production)
