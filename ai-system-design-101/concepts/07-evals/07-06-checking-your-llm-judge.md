# 7.6 Checking your LLM judge

How to check that an LLM judge agrees with people who know the domain before you trust its numbers.

[DIAGRAM: a set of answers labeled pass or fail by a domain expert, the same answers graded by the LLM judge, and a small table showing where they agree, where the judge passed what the expert failed, and where it failed what the expert passed.]

An LLM judge can grade thousands of answers, but its numbers only mean something if it agrees with the people who know what a good answer is.

So start with human labels: someone who knows the domain grades a set of answers as pass or fail with a short reason, for example 100 answers that include both good and bad ones.

Run the judge on the same answers and compare.

Look at two numbers separately, how many of the expert's fails the judge also failed and how many of the expert's passes it also passed, because overall agreement looks high when most answers pass and the judge passes almost everything.

Read every case where they disagree, change the judge prompt, the pass definition or the examples, and then measure again on labeled answers you didn't look at while making those changes.

Repeat the comparison when you change the judge model or prompt, and from time to time on fresh production traces, because your users' questions change.

## What breaks in production

- a judge that agrees with the expert on most answers only because most answers pass, while it misses the fails
- tuning the judge prompt on the same labeled answers you use to measure it
- labels written by someone who doesn't know the domain, so the judge is checked against wrong labels

## Try it

Label 50 of your app's answers as pass or fail yourself, run your judge on them, and count how many of your fails it caught.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.5 Code checks and LLM judges](./07-05-code-checks-and-llm-judges.md) | Next: [7.7 Building an eval set](./07-07-building-an-eval-set.md)

Related: [7.5 Code checks and LLM judges](./07-05-code-checks-and-llm-judges.md), [U20 How an LLM judge grades an answer](../../under-the-hood/20-how-an-llm-judge-grades-an-answer.md), [C24 LLM judge vs human review](../../which-one-to-choose/24-llm-judge-vs-human-review.md)

Go deeper: [Check your LLM judge](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge)
