# 12.7 Cheatsheet: which pattern for which problem

A lookup from the problem you see in production to the pattern that addresses it.

[DIAGRAM: a two-column map with production problems on the left and the matching pattern on the right, each pattern tagged with the zone of the request path where it acts.]

Find the row that matches what you see in your traces, your bill or your incident reports, then open the pattern page.

| Problem you see | Pattern | Page |
|---|---|---|
| paying again and again for the same answer | semantic cache | [9.4 Caching LLM responses](../09-production/09-04-caching-llm-responses.md) |
| an expensive model answering easy requests | model router | [9.5 Model routing](../09-production/09-05-model-routing.md) |
| one model can't meet cost, privacy and quality together | hybrid fleet | [12.3 Hybrid fleet](./12-03-hybrid-fleet.md) |
| unsafe input in, unsafe output out | guardrail sandwich | [8.4 Guardrail sandwich](../08-guardrails-and-security/08-04-guardrail-sandwich.md) |
| an agent calling any code or API it wants | tool registry and sandbox | [12.4 Tool registry and sandbox](./12-04-tool-registry-and-sandbox.md) |
| an agent taking actions you can't undo | human approval step | [6.9 Human approval steps](../06-agents-and-tools/06-09-human-approval-steps.md) |
| wrong numbers or IDs in answers | exact values pattern | [12.2 Exact values pattern](./12-02-exact-values-pattern.md) |
| answers that their sources don't support | retrieve, generate, verify | [12.5 Retrieve, generate, verify](./12-05-retrieve-generate-verify.md) |
| one prompt handling too many kinds of requests | router plus specialists | [12.6 Router plus specialists](./12-06-router-plus-specialists.md) |
| provider outages and failed outputs | fallback chain | [9.7 Fallback chain](../09-production/09-07-fallback-chain.md) |
| long tasks blocking requests | async job queue | [9.8 Async job queue for long tasks](../09-production/09-08-async-job-queue-for-long-tasks.md) |

Several patterns can sit on one request path, for example a cache and a router at the gateway, so add them one at a time and run your evals after each one.

If no row matches a problem you have measured, you don't need a new pattern yet.

## What breaks in production

- a pattern picked from a guessed symptom instead of a measured one
- 5 patterns added in one release, so nobody can tell which one helped and which one hurt

## Try it

Pick the most frequent problem from last week's traces, find its row, and write down how you will measure whether the pattern fixed it.

---

Part 1: Concepts > Design patterns | Last checked: December 2026

Previous: [12.6 Router plus specialists](./12-06-router-plus-specialists.md) | Next: [13.1 How to answer an AI system design question](../13-interview-corner/13-01-how-to-answer-an-ai-system-design-question.md)

Related: [12.1 AI system design patterns map](./12-01-ai-system-design-patterns-map.md), [13.1 How to answer an AI system design question](../13-interview-corner/13-01-how-to-answer-an-ai-system-design-question.md), [9.1 Notebook to production checklist](../09-production/09-01-notebook-to-production-checklist.md)

Go deeper: [Design patterns for AI systems](https://www.masterdexter.io/learn/ai-system-design/patterns)
