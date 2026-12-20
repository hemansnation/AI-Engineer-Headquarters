# 13.4 Cut an LLM bill in half

A short answer frame for an LLM bill that doubled and needs to come down without losing quality.

[DIAGRAM: a cost breakdown by feature, model and prompt version, followed by levers ordered from cheapest and safest to most work, each with an eval gate before the next one.]

1. clarify: what changed (a new feature, a longer prompt, a new model, more users), which features, models and tenants make up the spend, what evals exist, and how much traffic can wait
2. measure: attribute every call by feature, model, prompt version, input, output and cached tokens, and user, because a doubled bill often has one cause like a prompt that grew or an agent loop
3. levers, cheapest first: prompt caching for stable prefixes, response caching, trimming the system prompt, history and retrieved chunks, capping output length, routing simple requests to smaller models, batch APIs for work that can wait, step and budget limits on agents, and a small fine-tuned model for one narrow high-volume task
4. trade-offs: each lever carries a quality risk, like wrong cache hits, missing context, cut-off answers or misrouted requests
5. evaluate: run the eval suite after each change and watch online metrics before moving to the next lever
6. report cost per successful task instead of cost per call, because a model at half the price that fails twice as often saves nothing

## What breaks in production

- a saving that lowers task success and moves the cost to support tickets and rework
- a cache threshold loosened to raise the hit rate, which starts serving wrong answers
- a dashboard of average cost per call that hides one agent loop driving most of the bill

## Try it

Group last month's spend by feature and prompt version, and find the single largest line.

---

Part 1: Concepts > Interview corner | Last checked: December 2026

Previous: [13.3 Design a semantic cache](./13-03-design-a-semantic-cache.md) | Next: [13.5 Reduce latency for a chat assistant](./13-05-reduce-latency-for-a-chat-assistant.md)

Related: [2.8 Cost of one request, one user and one month](../02-llm-calls/02-08-cost-of-one-request-one-user-and-one-month.md), [9.11 Cost monitoring](../09-production/09-11-cost-monitoring.md), [9.5 Model routing](../09-production/09-05-model-routing.md)

Go deeper: [Reduce LLM cost](https://www.masterdexter.io/learn/career-and-interviews/questions/reduce-llm-cost)
