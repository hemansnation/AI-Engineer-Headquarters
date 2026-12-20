# 7.4 Pass or fail checks

Why a clear yes or no check tells you more than a score from 1 to 5.

[DIAGRAM: one model answer going into 3 separate checks (cites a real source, follows the output format, answers the question asked), each returning pass or fail with a reason, next to a single 1 to 5 score with a question mark.]

A pass or fail check asks one specific question about an answer, like whether it cites a document that exists or whether it refused a request for another customer's data, and returns yes or no.

A score from 1 to 5 looks more detailed, but two reviewers often give the same answer a 3 and a 4 for different reasons, and an average of those scores doesn't tell you what to fix.

Pass or fail makes you decide what good means before anyone grades, which forces you to write the requirement down.

So split quality into separate checks, one for each failure type you found in your traces, instead of one overall score.

A failed check points to a specific problem, and the pass rate of each check tells you whether a change made that problem better or worse.

Ask for a short reason with every fail, because the reason is what you read when you decide what to change.

## What breaks in production

- one check that mixes 4 requirements, so a fail doesn't say which one broke
- an average score that moves from 3.6 to 3.8 and nobody can say whether anything improved
- no written definition of pass, so two reviewers grade the same answer differently

## Try it

Take your vaguest quality metric, split it into 3 pass or fail questions, and grade 20 of your app's answers with them.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.3 Reading traces to find failures](./07-03-reading-traces-to-find-failures.md) | Next: [7.5 Code checks and LLM judges](./07-05-code-checks-and-llm-judges.md)

Related: [7.3 Reading traces to find failures](./07-03-reading-traces-to-find-failures.md), [7.5 Code checks and LLM judges](./07-05-code-checks-and-llm-judges.md), [7.6 Checking your LLM judge](./07-06-checking-your-llm-judge.md)

Go deeper: [Pass/fail vs Likert scores](https://www.masterdexter.io/learn/evals-and-reliability/pass-fail-vs-likert)
