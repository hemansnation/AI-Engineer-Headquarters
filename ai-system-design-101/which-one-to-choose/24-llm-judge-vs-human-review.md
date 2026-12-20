# C24 LLM judge vs human review

Whether a model or a person should grade your system's outputs.

[DIAGRAM: A set of outputs graded by an LLM judge with a rubric, a smaller sample graded by human reviewers, and an agreement score comparing the two.]

An LLM judge is a model that grades your system's outputs against criteria you write, so you can score thousands of responses quickly and run it on every change.

Human review is people, often domain experts, reading outputs and marking them pass or fail, which is slower and costs more, but it is how you find out what good means for your product.

A judge is only as useful as its agreement with people, so you need human labels first to check the judge before you trust its scores.

## How they differ

| | LLM judge | Human review |
|---|---|---|
| Scale | thousands of outputs, quickly | limited by people's time |
| Cost per output | low | high |
| Good at | clear, written criteria | domain judgment and new kinds of failure |
| Risk | its own biases, like favouring longer answers | reviewers disagree with each other |

## Pick an LLM judge when

- your criteria are clear and the judge agrees with human labels on a test set
- you need to grade every release in CI

## Pick human review when

- you are defining your eval criteria for the first time
- mistakes have a real cost, like in medical, legal or financial answers
- you are checking the judge itself

## You can use both

People label a sample, you adjust the judge until it agrees with them, then the judge grades at scale while people keep reviewing a smaller sample on a regular schedule.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C23 Guardrails vs evals](./23-guardrails-vs-evals.md) | Next: [C25 Offline evals vs online evals](./25-offline-evals-vs-online-evals.md)

Related: [7.5 Code checks and LLM judges](../concepts/07-evals/07-05-code-checks-and-llm-judges.md), [7.6 Checking your LLM judge](../concepts/07-evals/07-06-checking-your-llm-judge.md), [U20 How an LLM judge grades an answer](../under-the-hood/20-how-an-llm-judge-grades-an-answer.md)

Go deeper: [Check your LLM judge](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge)
