# P6 How LinkedIn's GenAI app stack grew to support agents

Source: [LinkedIn, The LinkedIn generative AI application tech stack: extending to build AI agents](https://news.linkedin.com/2025/linkedin-s-ai-stack--expanding-to-build-tomorrow-s-agents)

How LinkedIn extended one shared GenAI platform so many teams can build agents on it.

[DIAGRAM: several agents registered in a skill registry and talking through LinkedIn's messaging layer, each with siloed memory, LangGraph inside each agent, OpenTelemetry traces flowing into offline evals, and a human approval step at key decisions.]

## Problem

LinkedIn wanted teams to build agents that reason, plan and act, starting with Hiring Assistant, without each team building its own orchestration, memory and tracing.

LinkedIn treats an agent as a front for several smaller agentic applications, which keeps each part modular.

## What they built

1. agents defined as gRPC services with a standard schema and registered in a skill registry that tracks each agent and how to call it
2. multi-agent coordination built on the existing messaging system, so a long task becomes ordered messages, threads give parallelism and retries come from the messaging layer
3. experiential memory, with memory stores siloed and every cross-component call authenticated and logged
4. LangGraph for agent logic, LangSmith for tracing and evals before production, and OpenTelemetry spans in production that feed offline evals and regression tests
5. human-in-the-loop steps where an agent asks for clarification or approval at key decisions

LinkedIn says it is adopting MCP and A2A step by step and moving away from its own skill registry.

## What you can take from it

- check what your company already runs, like messaging, auth and tracing, before you build agent infrastructure
- keep one interface between your agents and their tools, so you can move to an open protocol later
- send production traces into your eval set, so a failure you find becomes a regression test

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P5 How LinkedIn built its Hiring Assistant agent](./05-how-linkedin-built-its-hiring-assistant-agent.md) | Next: [P7 How Uber's QueryGPT writes SQL from a question](./07-how-uber-s-querygpt-writes-sql-from-a-question.md)

Related: [9.10 Observability and tracing](../concepts/09-production/09-10-observability-and-tracing.md), [6.9 Human approval steps](../concepts/06-agents-and-tools/06-09-human-approval-steps.md), [6.4 MCP: connecting tools to any model](../concepts/06-agents-and-tools/06-04-mcp-connecting-tools-to-any-model.md)

Go deeper: [Agent platform reference architecture](https://www.masterdexter.io/learn/ai-system-design/reference/agent-platform)
