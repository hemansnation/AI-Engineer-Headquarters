# 2.8 Cost of one request, one user and one month

How to estimate what your AI feature costs, starting from the tokens in one request.

[DIAGRAM: 3 stacked calculations: tokens per request times price per token gives cost per request, times model calls and actions per user gives cost per user, times users and days gives cost per month.]

Start with one request, and count its input tokens (system prompt, history, retrieved text, tool definitions and the question) and its output tokens, including any reasoning tokens.

Multiply each count by your model's current price per token from the provider's pricing page and add them, which gives you the cost of one model call.

Then count how many model calls one user action makes, because an agent or a RAG pipeline with query rewriting can make several calls to answer one question.

Multiply that by how many actions a typical user does per day, then by the number of users and days, and you have a monthly estimate.

Add a margin for retries, longer conversations and heavy users, because an average hides the users who cost you the most.

Once you have real traffic, replace your guesses with numbers from your logs, since the estimate is only as good as your assumptions about usage.

The same breakdown shows you where to cut, for example by caching a repeated prompt prefix, trimming history or sending simple requests to a smaller model.

## What breaks in production

- an estimate based on the demo prompt, while production requests carry much more context
- an agent that loops on hard tasks, so a few users cost far more than the average
- a free tier with no limit per user

## Try it

Calculate the cost of one real request from your logs, then multiply it out to one user and one month at your expected usage.

---

Part 1: Concepts > LLM calls | Last checked: December 2026

Previous: [2.7 Rate limits, retries and timeouts](./02-07-rate-limits-retries-and-timeouts.md) | Next: [2.9 Choosing a model: large, small, reasoning, open-weight](./02-09-choosing-a-model-large-small-reasoning-open-weight.md)

Related: [2.2 Tokens: what you pay for](./02-02-tokens-what-you-pay-for.md), [9.11 Cost monitoring](../09-production/09-11-cost-monitoring.md), [13.4 Cut an LLM bill in half](../13-interview-corner/13-04-cut-an-llm-bill-in-half.md)

Go deeper: [LLM pricing math](https://www.masterdexter.io/learn/llm-fundamentals/llm-pricing-math)
