# C23 Guardrails vs evals

Whether you need a check that stops a bad answer now or a measurement that tells you how good the system is.

[DIAGRAM: A live request passing through an input check, the model and an output check that can block the response, next to an offline eval set running through the same system and producing a score per release.]

A guardrail is a check that runs on every live request, before or after the model, and can block, change or reroute a response right then, like stopping personal data from leaving or rejecting output that isn't valid JSON.

An eval measures how well your system does on a set of examples, offline before a release or on sampled production traffic, and tells you whether a change made things better or worse.

Guardrails protect one user at a time and evals tell you about the system as a whole, so a guardrail without evals can't tell you how often it blocks good answers, and evals without guardrails can't stop a bad answer from reaching a user.

## How they differ

| | Guardrails | Evals |
|---|---|---|
| When it runs | inline, on every request | before release or on sampled traffic |
| What it does | blocks, fixes or reroutes one response | measures quality across many responses |
| Latency budget | must be fast | can be slow and thorough |
| Output | allow or block | scores and failure cases |

## Pick guardrails when

- a single bad output causes real harm, like leaked data or a tool call that deletes something
- the output must meet a hard rule, like a valid schema

## Pick evals when

- you are changing a prompt, model or retrieval step and need to know if quality dropped
- you want to find which kinds of requests fail most often

## You can use both

Production systems need both, and the same check can do both jobs, like a fast schema check that blocks bad output inline and also counts failures for your eval dashboard.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C22 Full precision vs quantized model](./22-full-precision-vs-quantized-model.md) | Next: [C24 LLM judge vs human review](./24-llm-judge-vs-human-review.md)

Related: [8.1 What guardrails are](../concepts/08-guardrails-and-security/08-01-what-guardrails-are.md), [7.10 Evals in CI: blocking a bad release](../concepts/07-evals/07-10-evals-in-ci-blocking-a-bad-release.md), [8.4 Guardrail sandwich](../concepts/08-guardrails-and-security/08-04-guardrail-sandwich.md)

Go deeper: [Guardrails vs evaluators](https://www.masterdexter.io/learn/evals-and-reliability/guardrails-vs-evaluators)
