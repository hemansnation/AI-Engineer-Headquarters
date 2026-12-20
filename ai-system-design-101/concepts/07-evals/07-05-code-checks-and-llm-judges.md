# 7.5 Code checks and LLM judges

When a few lines of code can check an answer and when you need a model to judge it.

[DIAGRAM: model output going first through code checks (valid JSON, required fields, cited ID exists, length) and then, only for what code can't decide, to an LLM judge that returns pass or fail with a reason.]

A code check is a normal function that tests the output, like parsing the JSON, checking a required field, running the generated SQL or checking that a cited document ID exists.

Code checks are fast, cheap and give the same result every time, so use them for everything that rules can decide.

An LLM judge is a model call that reads the input and the output and answers a question that needs understanding, like whether every claim is supported by the retrieved context or whether the reply promised something the policy doesn't allow.

Give the judge one question per call, a written definition of pass and fail, and a few labeled examples, and ask for its reason along with the verdict so you can read why it decided.

A judge is a model too, so it can be wrong, it costs money on every run, and its behaviour can shift when the provider updates the model.

So treat a new judge as untrusted until you have compared it with human labels, which is what the next page covers.

Start with code checks, and add a judge only for the failure types code can't catch.

## What breaks in production

- an LLM judge asked whether the output is valid JSON, which a parser answers better
- one judge prompt grading 5 things at once and returning a vague overall score
- pass rates that change after the provider updates the judge model, with no change in your app

## Try it

List your current checks, mark the ones a function could do instead of a model, and move those to code.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.4 Pass or fail checks](./07-04-pass-or-fail-checks.md) | Next: [7.6 Checking your LLM judge](./07-06-checking-your-llm-judge.md)

Related: [7.6 Checking your LLM judge](./07-06-checking-your-llm-judge.md), [U20 How an LLM judge grades an answer](../../under-the-hood/20-how-an-llm-judge-grades-an-answer.md), [C24 LLM judge vs human review](../../which-one-to-choose/24-llm-judge-vs-human-review.md)

Go deeper: [Check your LLM judge](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge)
