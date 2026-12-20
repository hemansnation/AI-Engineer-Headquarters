# P29 How Stripe built agents for financial compliance

Source: [AWS Machine Learning blog, Production-grade AI agents for financial compliance: lessons from Stripe](https://aws.amazon.com/blogs/machine-learning/production-grade-ai-agents-for-financial-compliance-lessons-from-stripe/), co-written by Stripe and AWS engineers

How Stripe splits a compliance review into small questions that agents research and human reviewers still answer.

[DIAGRAM: a compliance review split into a graph of sub-questions, each sent to a ReAct agent that calls internal data tools through an LLM proxy, with the agent's research shown to a human reviewer who answers every sub-question, and the full trace logged.]

## Problem

The post says Stripe's compliance analysts spent up to 80% of their time gathering documents from separate systems instead of assessing risk.

## What they built

1. a review split into small sub-tasks arranged as a directed acyclic graph, so agents only answer vetted questions and the review covers every required area
2. a ReAct agent for each sub-question that calls internal data sources as tools until it has enough to answer
3. human reviewers who still answer every sub-task and use the agent's output as pre-fetched research
4. a separate agent service, because agents wait on network calls and can run for minutes, and an internal LLM proxy in front of Amazon Bedrock for model fallbacks and monitoring
5. prompt caching for long agent loops, and the full trace of every tool call and reasoning step logged for compliance review

Stripe reports a 26% reduction in median review handling time, which the post calls early progress, and over 96% helpfulness ratings from reviewers.

## What you can take from it

- in a regulated workflow, let agents gather evidence and keep the decision with a person
- break the review into fixed questions, so you can test each one before reviewers see it
- log every tool call and reasoning step, because someone may later ask why a decision was made

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P28 How Duolingo makes lessons with LLMs and experts](./28-how-duolingo-makes-lessons-with-llms-and-experts.md) | Next: [P30 How OpenAI's file search tool chunks and searches your files](./30-how-openai-s-file-search-tool-chunks-and-searches-your-files.md)

Related: [6.9 Human approval steps](../concepts/06-agents-and-tools/06-09-human-approval-steps.md), [8.10 Audit logs](../concepts/08-guardrails-and-security/08-10-audit-logs.md), [6.5 Planning patterns: ReAct and plan-and-execute](../concepts/06-agents-and-tools/06-05-planning-patterns-react-and-plan-and-execute.md)

Go deeper: [Human in the loop](https://www.masterdexter.io/learn/agents-and-tool-use/human-in-the-loop)
