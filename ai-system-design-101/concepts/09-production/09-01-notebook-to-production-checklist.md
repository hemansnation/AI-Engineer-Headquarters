# 9.1 Notebook to production checklist

What has to change before the AI feature that works in your notebook can serve real users.

[DIAGRAM: a notebook cell calling an LLM on the left, and on the right the same call wrapped in config, secrets, a timeout and retry, output validation, tracing, evals and a cost limit before it reaches users.]

In a notebook, you call the model once, read the output yourself, and change the prompt when something looks wrong.

In production, nobody reads each output, the input comes from users you don't control, and the provider can be slow or down at the moment a request arrives.

So most of the work is not the model call, it is everything around it.

Before you build any of this, check whether a script or a normal workflow already solves the problem, because the cheapest AI system to run is the one that doesn't need an LLM call.

If it does need one, check these before launch:

- API keys in a secrets manager, never in the code or the notebook
- prompt, model name and settings in versioned config, not strings pasted into the code
- a timeout and retries with backoff on every model call
- model output validated against a schema before your code uses it
- a trace for every request with the prompt version, model, tokens and latency
- an eval set of real examples that you run before every change
- a daily spending alert and a limit per user
- a fallback for when the model call fails, even if it is a clear error message

## What breaks in production

- a prompt edited directly in production with no record of the version that worked
- a model call with no timeout that holds the request open until the user gives up
- your code crashes on a JSON parse because the model added a sentence before the JSON

## Try it

Move your notebook's model call into a function with a timeout, a retry and schema validation, and run it on 20 inputs you didn't write yourself.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [8.10 Audit logs](../08-guardrails-and-security/08-10-audit-logs.md) | Next: [9.2 Latency: where the time goes](./09-02-latency-where-the-time-goes.md)

Related: [7.10 Evals in CI: blocking a bad release](../07-evals/07-10-evals-in-ci-blocking-a-bad-release.md), [9.10 Observability and tracing](./09-10-observability-and-tracing.md), [2.7 Rate limits, retries and timeouts](../02-llm-calls/02-07-rate-limits-retries-and-timeouts.md)

Go deeper: [Notebook to production checklist](https://www.masterdexter.io/learn/llmops/notebook-to-production-checklist)
