# U20 How an LLM judge grades an answer

How one model checks another model's answer against a criterion you define.

[DIAGRAM: a question, the app's answer and the retrieved context going into a judge prompt with a rubric, the judge returning a short reasoning and a pass or fail label, and those labels compared with human labels.]

You are following one answer being graded by an LLM judge during an eval run.

## Step by step

1. you pick one criterion to check, for example whether the answer is supported by the retrieved context
2. you write a judge prompt with that criterion, what counts as pass and fail, and a few labeled examples
3. the judge receives the question, the answer and the context or a reference answer
4. it writes a short reasoning, then a pass or fail label, returned as structured output
5. your code parses the label and stores it with the trace
6. on a sample, you compare the judge's labels with human labels to see how often they agree
7. you fix the prompt where they disagree, then run the judge on many more answers

## Why it matters

A judge lets you grade thousands of answers on things code can't check, like tone or whether a claim is supported, but it is a model with its own errors.

A pass or fail on one criterion is easier to check against humans than a 1 to 10 score on everything, and you trust the judge only after you have measured that agreement.

## What breaks in production

- a judge that prefers longer answers, so verbose answers pass more often
- a judge prompt that changed between runs, so this week's scores can't be compared with last week's
- an LLM judge used for something code can check, like valid JSON, adding cost and errors

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U19 How text-to-SQL turns a question into a query](./19-how-text-to-sql-turns-a-question-into-a-query.md) | Next: [U21 How prompt injection hides in a web page or email](./21-how-prompt-injection-hides-in-a-web-page-or-email.md)

Related: [7.5 Code checks and LLM judges](../concepts/07-evals/07-05-code-checks-and-llm-judges.md), [7.6 Checking your LLM judge](../concepts/07-evals/07-06-checking-your-llm-judge.md), [C24 LLM judge vs human review](../which-one-to-choose/24-llm-judge-vs-human-review.md)

Go deeper: [Check your LLM judge](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge)
