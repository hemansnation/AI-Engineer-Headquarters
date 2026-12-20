# 8.1 What guardrails are

What a guardrail does in an AI system and how it differs from an eval.

[DIAGRAM: a request passing through an input check before the model and an output check after it, each able to allow, change or block, with a separate eval box that reads saved traces offline.]

A guardrail is a check that runs on live requests in production and can stop or change them, before a request reaches the model or before an answer reaches the user.

An eval is different, it runs on a test set or on saved traces and tells you how well the system works, but it doesn't stop anything for a live user.

A guardrail can be plain code, like a length limit, a pattern match for card numbers or a schema check, a small classifier, or another model call that decides whether the content is allowed.

Each guardrail either allows the content, changes it, for example by masking a phone number, or blocks it and returns a safe reply.

Guardrails add latency and cost to every request, and they make mistakes in both directions, blocking good requests and missing bad ones, so measure both on real traffic.

Don't rely on the system prompt as a guardrail, because a user can talk the model out of its instructions.

Put hard limits, like who can see which data and which tools an agent can call, in your code and permissions, where the model can't change them.

## What breaks in production

- a guardrail that blocks so many normal questions that users stop using the feature
- safety rules written only in the system prompt, which a user gets around with a clever message
- guardrails with no logging, so nobody knows how often they block or what they miss

## Try it

List every rule your app must never break, and write next to each one whether code, a guardrail model or only the prompt enforces it.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [7.11 Testing with simulated users](../07-evals/07-11-testing-with-simulated-users.md) | Next: [8.2 Input guardrails](./08-02-input-guardrails.md)

Related: [8.4 Guardrail sandwich](./08-04-guardrail-sandwich.md), [C23 Guardrails vs evals](../../which-one-to-choose/23-guardrails-vs-evals.md), [8.2 Input guardrails](./08-02-input-guardrails.md)

Go deeper: [Guardrails vs evaluators](https://www.masterdexter.io/learn/evals-and-reliability/guardrails-vs-evaluators)
