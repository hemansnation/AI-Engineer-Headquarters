# 3.6 Validating model output

Checking what the model returned before your code or your user trusts it.

[DIAGRAM: the model's output passing through checks for schema, business rules and content, with a passing output going to the user and a failing one going to a retry, a safe fallback or a person.]

Treat model output as untrusted input and check it before your code acts on it or a user sees it, the same way you would check data from an external API.

Start with the checks your code can do exactly.

Parse the output against the schema, check required fields and types, and then check business rules, like a date in the future, an amount within a range or an ID that exists in your database.

Then check the content, like whether the answer contains personal data, links you didn't provide or claims that aren't in the retrieved sources.

Some checks need judgement, like whether the answer stays on topic, and for those a second model call can act as a checker, though it adds latency and cost and the checker can be wrong too.

When a check fails, you can retry with the error message added to the prompt, fall back to a safe default answer, or send the case to a person.

Log every failed check, because the failures show you where your prompt or your retrieval needs work.

## What breaks in production

- valid JSON with a made-up order number that your code passes to the refund system
- an endless retry loop when the model keeps making the same mistake
- an output check that runs after the answer has already streamed to the user

## Try it

Add one business rule check to an output your code uses today and log how often it fails over a week.

---

Part 1: Concepts > Prompts and structured output | Last checked: December 2026

Previous: [3.5 Function calling](./03-05-function-calling.md) | Next: [3.7 Prompt versioning](./03-07-prompt-versioning.md)

Related: [3.4 Structured output: getting JSON back](./03-04-structured-output-getting-json-back.md), [8.3 Output guardrails](../08-guardrails-and-security/08-03-output-guardrails.md), [7.5 Code checks and LLM judges](../07-evals/07-05-code-checks-and-llm-judges.md)

Go deeper: [Reliability patterns](https://www.masterdexter.io/learn/evals-and-reliability/reliability-patterns)
