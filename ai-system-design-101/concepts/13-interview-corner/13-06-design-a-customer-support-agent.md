# 13.6 Design a customer support agent

A short answer frame for a support agent that answers policy questions and takes limited actions on orders.

[DIAGRAM: an authenticated chat going through a gateway, input guardrails and an intent router, then to policy RAG, order tools or a human handoff, with output checks before every reply.]

1. clarify: channels, languages, which actions are allowed and their limits (order status, refunds, cancellations), the latency target, and what must never happen, like a refund promised outside policy or another customer's data shown
2. components: authenticated chat, a gateway with rate limits and a cache for policy FAQs, input guardrails for PII and prompt injection, an intent router, RAG over versioned policy documents, order and refund tools that run with the customer's own token, output checks, a handoff to a person, and tracing
3. data flow: policy questions are answered from retrieved policy with citations, order questions use only the values the tools return, refunds above a threshold go to a person, and complaints or low confidence are handed off early with a summary
4. trade-offs: more autonomy resolves more conversations and adds risk, early handoff protects the customer and adds staff load, and cached policy answers go stale without versioning
5. evaluate: policy accuracy on sampled answers, correct handoffs in both directions, resolution without escalation, repeat contact within 7 days, and multi-turn tests for hijacked instructions
6. cost and latency: a first token target measured per turn, small models for simple FAQs, and cost per resolved conversation instead of cost per message

## What breaks in production

- the agent promises a refund that policy doesn't allow
- tools run with a service account, so a customer can read another customer's order
- a handoff without a summary, so the customer repeats everything to the person

## Try it

Write the 5 things your support assistant must never do, and add one test conversation for each to your eval set.

---

Part 1: Concepts > Interview corner | Last checked: December 2026

Previous: [13.5 Reduce latency for a chat assistant](./13-05-reduce-latency-for-a-chat-assistant.md) | Next: [13.7 Design text-to-SQL for business users](./13-07-design-text-to-sql-for-business-users.md)

Related: [6.9 Human approval steps](../06-agents-and-tools/06-09-human-approval-steps.md), [8.5 Prompt injection: direct and indirect](../08-guardrails-and-security/08-05-prompt-injection-direct-and-indirect.md), [12.4 Tool registry and sandbox](../12-design-patterns/12-04-tool-registry-and-sandbox.md)

Go deeper: [Design a customer support agent](https://www.masterdexter.io/learn/career-and-interviews/questions/design-customer-support-agent)
