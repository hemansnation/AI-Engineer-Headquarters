# 9.7 Fallback chain

What your app does when the model call fails.

[DIAGRAM: a request trying the primary model, retrying once on a short error, then trying the same model through a second provider, then a different model, and finally returning a message that needs no model, with a time limit on the whole chain.]

Every provider has outages, rate limits and slow periods, so your model call will fail at some point, and the question is what the user sees when it does.

A fallback chain is an ordered list of things to try: the main model, then the same model through another provider or region, then a different model, and finally a response that needs no model, like a cached answer or a clear message that the feature is unavailable.

Retries and fallbacks solve different problems, because a retry helps with a short error and a fallback helps when the provider stays down.

Give the whole chain a time budget, because 3 attempts that each wait 30 seconds for a timeout keep the user waiting for a minute and a half.

Your prompt may not work the same way on the fallback model, so run your eval set on every model in the chain before you need it.

Log which step answered each request, so you know how often your users are getting the fallback.

## What breaks in production

- a fallback model that was never tested and returns JSON your parser can't read
- every client retrying at the same moment, which keeps an overloaded provider down longer
- the app quietly runs on a weaker fallback for a week and nobody notices

## Try it

Make your primary model call fail on purpose in a test environment, and check what the user sees and how long it takes.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.6 LLM gateway](./09-06-llm-gateway.md) | Next: [9.8 Async job queue for long tasks](./09-08-async-job-queue-for-long-tasks.md)

Related: [2.7 Rate limits, retries and timeouts](../02-llm-calls/02-07-rate-limits-retries-and-timeouts.md), [9.6 LLM gateway](./09-06-llm-gateway.md), [9.13 Incident response](./09-13-incident-response.md)

Go deeper: [Fallback chain](https://www.masterdexter.io/learn/ai-system-design/patterns/fallback-chain)
