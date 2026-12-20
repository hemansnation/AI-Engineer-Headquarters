# 8.3 Output guardrails

What to check on a model's answer before a user or another system sees it.

[DIAGRAM: model output going through output checks (schema validation, value ranges, PII and secret scan, grounding check against retrieved sources, policy check) and then to the user, with failed outputs retried, fixed in code or replaced by a safe reply.]

An output guardrail checks what the model produced before it is shown to a user, saved, or used to call another system.

Start with structure: if the output should be JSON or a tool call, validate it against the schema and reject values outside the allowed range, like a refund larger than the order total.

Then check content: personal data or secrets that shouldn't be in the reply, claims the retrieved documents don't support, promises the business can't keep, or text that breaks your content policy.

When a check fails, you can retry with the error added to the prompt, fix it in code, for example by masking an email address, or return a safe fallback reply.

Streaming makes this harder, because the user sees text before the full answer exists, so decide which checks run on partial text as it streams and which must pass before you show anything.

Output checks matter most when the answer triggers an action, because a wrong value written to a database is harder to undo than a wrong sentence.

## What breaks in production

- an answer streamed to the user before the PII scan ran on it
- a retry loop with no limit, so one bad output calls the model again and again
- a grounding check that only confirms a citation exists, not that it supports the claim

## Try it

Pick the field in your output that would cause the most damage if wrong, and add a code check that rejects values outside its allowed range.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [8.2 Input guardrails](./08-02-input-guardrails.md) | Next: [8.4 Guardrail sandwich](./08-04-guardrail-sandwich.md)

Related: [8.2 Input guardrails](./08-02-input-guardrails.md), [8.4 Guardrail sandwich](./08-04-guardrail-sandwich.md), [3.6 Validating model output](../03-prompts-and-structured-output/03-06-validating-model-output.md)

Go deeper: [Guardrail sandwich](https://www.masterdexter.io/learn/ai-system-design/patterns/guardrail-sandwich)
