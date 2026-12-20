# 8.2 Input guardrails

What to check on a request before it reaches the model.

[DIAGRAM: a user message and an uploaded file going through input checks (size limit, file type, PII detection, topic check, injection classifier) before the prompt is built, with blocked requests getting a fixed reply.]

An input guardrail checks what comes into your system before you spend a model call on it.

Start with the cheap checks in code: length and file size limits, allowed file types, rate limits per user, and a schema check on structured input.

Then add checks that need understanding, like whether the request is something your app should handle at all, whether it holds personal data you shouldn't send to the model provider, or whether it looks like an attempt to override your instructions.

An off-topic check stops your support bot from doing free work for anyone who finds it, which protects your bill as well as your brand.

Input checks also apply to content the user didn't type, like retrieved documents, web pages and tool results, because instructions can hide there too.

No input check catches every prompt injection, so treat them as one layer and keep permissions tight behind them.

Run the cheap checks first, and run slower model-based checks alongside other work where you can, so they add less latency.

## What breaks in production

- a topic filter so strict that it blocks normal follow-up questions
- user messages checked but uploaded PDFs passed straight to the model
- an injection classifier treated as the whole defence, so the agent keeps permissions it doesn't need

## Try it

Send your app 20 requests it should refuse and 20 normal ones that look similar, and count how many of each your input checks handle correctly.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [8.1 What guardrails are](./08-01-what-guardrails-are.md) | Next: [8.3 Output guardrails](./08-03-output-guardrails.md)

Related: [8.3 Output guardrails](./08-03-output-guardrails.md), [8.5 Prompt injection: direct and indirect](./08-05-prompt-injection-direct-and-indirect.md), [8.6 PII and data leakage](./08-06-pii-and-data-leakage.md)

Go deeper: [LLM threat model](https://www.masterdexter.io/learn/security-and-governance/llm-threat-model)
