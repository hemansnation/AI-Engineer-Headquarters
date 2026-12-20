# P16 How Swiggy built a support agent

Source: [Databricks blog, Redefining customer support: Swiggy's enterprise-scale AI agent built on Databricks](https://www.databricks.com/blog/redefining-customer-support-swiggys-enterprise-scale-ai-agent-built-databricks), the vendor's account published on its own blog, covering how Swiggy moved from a rule-based support engine to agents running on Databricks tools.

How a food-delivery support bot moved from intent classification to separate agents per issue, with rules, required tool calls and a human fallback.

[DIAGRAM: a customer message going through rule-based routing to one of several agents, one per issue type, each agent calling order tools, with a gateway in front of the models, a fallback path to a human agent, and traces flowing to monitoring.]

## Problem

The post says Swiggy's rule-based support engine could not scale well, personalize answers or handle complex questions, and the goals were to automate more queries, absorb demand spikes and reduce handling time.

## What they built

1. an LLM that classified intent and formatted answers from backend data
2. RAG for more context, which still needed hardcoded branching per intent
3. stateful, graph-based agents, with a separate agent for each type of issue so a conversation with several intents can be split
4. rule-based routing next to the LLM, after LLM-only agent assignment reached 90% accuracy according to the post
5. a gateway with guardrails and model fallbacks, step tracing, LLM judges, and a fallback to human agents

The post says fine-tuning caused catastrophic forgetting, so the team stayed with prompt engineering, and that stale answers were fixed by requiring at least one tool call.

It also reports that 100% of customer queries were automated, with no time period or definition given.

## What you can take from it

- when an LLM routes most requests correctly but not all, put rules in front of it for the cases you can name
- if your agent answers from memory when it should look up live data, make the tool call required instead of optional
- build the human fallback path before launch, not after the first bad conversation

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P15 How Swiggy's Hermes grew from text-to-SQL into a data analyst](./15-how-swiggy-s-hermes-grew-from-text-to-sql-into-a-data-analyst.md) | Next: [P17 How Razorpay's multi-agent system finds the root cause of incidents](./17-how-razorpay-s-multi-agent-system-finds-the-root-cause-of-incidents.md)

Related: [13.6 Design a customer support agent](../concepts/13-interview-corner/13-06-design-a-customer-support-agent.md), [9.7 Fallback chain](../concepts/09-production/09-07-fallback-chain.md), [6.9 Human approval steps](../concepts/06-agents-and-tools/06-09-human-approval-steps.md)

Go deeper: [Customer support assistant](https://www.masterdexter.io/learn/ai-system-design/reference/customer-support-assistant)
