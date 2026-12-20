# P5 How LinkedIn built its Hiring Assistant agent

Source: [InfoQ, Lessons learned from building LinkedIn's first agent: Hiring Assistant (QCon London 2025 talk by LinkedIn engineers)](https://infoq.com/presentations/LinkedIn-agent-hiring-assistant)

How LinkedIn split its recruiter agent into a supervisor and sub-agents on top of a shared platform.

[DIAGRAM: a recruiter's hiring request going to a supervisor agent that calls an intake agent to build qualifications and a sourcing agent to run searches, with candidates evaluated by a fine-tuned smaller model and returned with evidence for each qualification.]

## Problem

In LinkedIn Recruiter, recruiters built searches from 40+ filters and reviewed long candidate lists by hand.

Hiring Assistant lets them describe the hire in plain language, attach a job posting or notes, and have the agent build qualifications, search and evaluate candidates.

## What they built

1. a supervisor agent that reads the intent and calls sub-agents as tools
2. an intake agent that turns the request into qualifications, and a sourcing agent that runs searches, possibly many in parallel
3. candidate evaluation on fine-tuned smaller models, because volume grows with the number of candidates, with evidence and citations for each qualification
4. messages on LinkedIn's existing messaging infrastructure for all user-to-agent and agent-to-agent communication, which gives persistence and retries for long tasks
5. working, long-term and collective memory

## What you can take from it

- give each sub-agent a defined input and output so you can evaluate it on its own, since errors multiply across stages (the speakers' example is 90% accuracy in 2 stages giving 81%)
- use plain code where a step needs no reasoning, which the speakers list as a lesson
- for tasks that take minutes, show an async flow with an expected time and a notification instead of a spinner

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P4 How Shopify built Sidekick, an agent for merchants](./04-how-shopify-built-sidekick-an-agent-for-merchants.md) | Next: [P6 How LinkedIn's GenAI app stack grew to support agents](./06-how-linkedin-s-genai-app-stack-grew-to-support-agents.md)

Related: [6.7 Multi-agent systems: planner, workers and reviewer](../concepts/06-agents-and-tools/06-07-multi-agent-systems-planner-workers-and-reviewer.md), [6.6 Agent memory and state](../concepts/06-agents-and-tools/06-06-agent-memory-and-state.md), [P6 How LinkedIn's GenAI app stack grew to support agents](./06-how-linkedin-s-genai-app-stack-grew-to-support-agents.md)

Go deeper: [Multi-agent systems](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems)
