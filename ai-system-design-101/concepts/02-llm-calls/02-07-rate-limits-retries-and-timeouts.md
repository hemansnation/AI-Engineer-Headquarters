# 2.7 Rate limits, retries and timeouts

What your code should do when the provider says slow down, returns an error or doesn't answer in time.

[DIAGRAM: a request reaching the provider and getting a 429 response, then retries with growing waits between them, and a fallback to a second model after the last retry.]

Every provider limits how much you can send, usually as requests per minute and tokens per minute, and when you go over, the API returns an error, often HTTP 429.

Providers also have bad days, with slow responses, 5xx errors and overloaded models, so your code has to expect failures as a normal event.

Retry errors that can succeed later, like rate limits, timeouts and server errors, and don't retry errors like a bad request or an invalid key, because they fail the same way every time.

Use exponential backoff with jitter, which means waiting longer after each failed attempt and adding a small random delay, so all your workers don't retry at the same moment.

If the response includes a retry-after header, wait at least that long.

Set a timeout on every call, sized to how long the model needs for your usual output, because a call with no timeout can hold a user request open for minutes.

Cap the number of retries, and after the last one, either fall back to another model or return a clear error to the user.

## What breaks in production

- retries without backoff that turn a short rate limit into a longer outage
- a retried request whose tool call already ran, so the action happens twice
- one large batch job using the whole rate limit, so live users get errors

## Try it

Force a 429 or a timeout in your staging environment and check what your user actually sees.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [2.6 Streaming responses](./02-06-streaming-responses.md) | Next: [2.8 Cost of one request, one user and one month](./02-08-cost-of-one-request-one-user-and-one-month.md)

Related: [9.7 Fallback chain](../09-production/09-07-fallback-chain.md), [6.11 When a tool fails: retries and recovery](../06-agents-and-tools/06-11-when-a-tool-fails-retries-and-recovery.md), [9.6 LLM gateway](../09-production/09-06-llm-gateway.md)

Go deeper: [Reliability patterns](https://www.masterdexter.io/learn/evals-and-reliability/reliability-patterns)
