# 9.11 Cost monitoring

Knowing what your AI features cost per request, per user and per feature before the invoice tells you.

[DIAGRAM: each model call emitting input tokens, output tokens, model, feature and user tags, rolled up into a dashboard by feature, user and model, with a daily budget alert.]

LLM cost grows with usage and with how each request is built, so a prompt change that doubles the context can double the bill without a single new user.

Record the input and output tokens of every call together with the model, the feature, the user or tenant and the prompt version, and calculate the cost from your provider's current prices.

With those fields you can answer the questions that matter: which feature costs the most, what one active user costs per month, and which prompt version made the cost jump.

Count every call, including retries, agent steps and reasoning tokens where your provider bills them, because those hidden calls are often where the money goes.

Watch output tokens closely too, because most providers charge more for them than for input tokens.

Set budget alerts per day, not only per month, and hard limits per user or per job, so one agent stuck in a loop or one abusive user can't spend the month's budget overnight.

## What breaks in production

- the monthly invoice is the first place anyone notices a spike
- retries are not counted, so the real cost per request is higher than the dashboard shows
- a new feature launches without a feature tag, so its cost disappears into a shared total

## Try it

Tag every model call in your app with a feature name, and after a week calculate the cost per feature and per active user.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.10 Observability and tracing](./09-10-observability-and-tracing.md) | Next: [9.12 Rollouts and model upgrades](./09-12-rollouts-and-model-upgrades.md)

Related: [2.8 Cost of one request, one user and one month](../02-llm-calls/02-08-cost-of-one-request-one-user-and-one-month.md), [13.4 Cut an LLM bill in half](../13-interview-corner/13-04-cut-an-llm-bill-in-half.md), [6.10 Loop limits and agent cost](../06-agents-and-tools/06-10-loop-limits-and-agent-cost.md)

Go deeper: [Cost monitoring](https://www.masterdexter.io/learn/llmops/cost-monitoring)
