# 12.1 AI system design patterns map

Where each design pattern sits on the path a request takes through an AI system.

[DIAGRAM: a request moving left to right through the gateway and cache, input guardrails, orchestration and tools, retrieval, the model and output checks, with each pattern placed on the zone where it acts.]

A design pattern is a reusable answer to a problem that keeps coming back across AI systems.

The easiest way to remember the patterns is by where they act on the path of a request.

- at the gateway: a semantic cache for repeated questions, a model router for easy requests, and a hybrid fleet when one model can't meet your cost, privacy and quality needs together
- at the edges: a guardrail sandwich that checks the input before the model and the output after it
- in orchestration: a tool registry and sandbox that limits what an agent can call, a human approval step for actions you can't undo, and router plus specialists when one prompt handles too many kinds of requests
- in retrieval and generation: retrieve, generate, verify for answers that must match their sources, and the exact values pattern for numbers and IDs that must match your data
- across every zone: a fallback chain for provider failures and an async job queue for tasks that take minutes

Start from the problem you see in your traces and then pick the pattern, because a pattern added without a problem behind it is more software to maintain and nothing more.

## What breaks in production

- patterns added on day 1 because a reference architecture had them, with no failure that called for them
- 2 patterns that work against each other, like a cache in front of an exact values route that serves yesterday's numbers
- each pattern tested on its own and never on the full request path

## Try it

Draw the path of one request in your app, mark the zone where most of your failures happen, and read the pattern for that zone first.

---

Part 1: Concepts > Design patterns | Last checked: December 2026

Previous: [11.4 Distillation](../11-changing-the-model/11-04-distillation.md) | Next: [12.2 Exact values pattern](./12-02-exact-values-pattern.md)

Related: [12.7 Cheatsheet: which pattern for which problem](./12-07-cheatsheet-which-pattern-for-which-problem.md), [1.3 Anatomy of an AI app: from user request to answer](../01-start-here/01-03-anatomy-of-an-ai-app-from-user-request-to-answer.md), [8.4 Guardrail sandwich](../08-guardrails-and-security/08-04-guardrail-sandwich.md)

Go deeper: [Design patterns for AI systems](https://www.masterdexter.io/learn/ai-system-design/patterns)
