# 9.14 Scaling from 10 to 10000 users

What changes in an AI system as usage grows, and which limit you will hit first.

[DIAGRAM: 3 stages side by side: a few users with one app calling one provider, a few hundred users adding retries, queues, per-user limits and cost alerts, and thousands of users adding caching, routing, a gateway and a second provider.]

At 10 users, one server calling one provider is fine, and most of your effort should go into whether the answers are right.

As usage grows, your own servers are rarely the first limit, because the heavy work happens at the provider, so the first limits are usually the provider's rate limits, counted in requests and tokens per minute, and your monthly bill.

The stages below are rough examples, and where you hit each one depends on your provider, your model and the size of your requests.

With a few hundred active users, you need retries with backoff, a queue for long tasks, limits per user and cost alerts.

With thousands, caching repeated answers, routing easy requests to smaller models and getting higher rate limits or a second provider usually matter more than adding servers.

Your data grows too, so check retrieval latency as the index and stored conversations get larger.

If you host models yourself, GPU capacity becomes the limit, and you plan it from tokens per second rather than requests.

You don't need to build for 10000 users when you have 10, but you should know which limit you'll reach first.

## What breaks in production

- launch day traffic hits the provider's rate limit and every user gets an error
- one large customer uses up the shared rate limit for everyone else
- vector search slows down after the index grows many times larger

## Try it

Calculate the tokens per minute your app uses at its busiest hour today, multiply it by 10, and compare that with the rate limit on your provider account.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.13 Incident response](./09-13-incident-response.md) | Next: [10.1 Data pipeline for an AI app](../10-data-and-feedback/10-01-data-pipeline-for-an-ai-app.md)

Related: [2.7 Rate limits, retries and timeouts](../02-llm-calls/02-07-rate-limits-retries-and-timeouts.md), [C17 Hosted API vs self-hosted model](../../which-one-to-choose/17-hosted-api-vs-self-hosted-model.md), [9.4 Caching LLM responses](./09-04-caching-llm-responses.md)

Go deeper: [Capacity and cost modelling](https://www.masterdexter.io/learn/ai-system-design/capacity-and-cost-modelling)
