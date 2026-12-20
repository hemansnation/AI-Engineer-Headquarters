# P1 How Anthropic built a multi-agent research system

Source: [Anthropic engineering blog, How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)

How a lead agent splits an open-ended research question across subagents that search in parallel.

[DIAGRAM: a user query going to a lead agent that saves its plan to memory, spawns 3 subagents that search in parallel in their own context windows, collects their findings, and passes the report through a citation agent before it reaches the user.]

## Problem

Research questions are open-ended, so you can't fix the steps in advance, and one agent following every lead in a single context window runs out of room and time.

Anthropic needed Claude's Research feature to follow leads across the web and connected tools over many turns.

## What they built

1. a lead agent reads the query, plans the approach and saves the plan to memory, so the plan survives when the context gets truncated
2. the lead spawns subagents, each with an objective, an output format, tool guidance and clear boundaries
3. subagents search in parallel in their own context windows and return condensed findings
4. the lead decides whether it needs more research
5. a citation agent attaches sources to the claims in the final report

Anthropic reports that this setup outperformed single-agent Claude Opus 4 by 90.2% on its internal research eval, and that multi-agent runs use about 15 times the tokens of a chat.

## What you can take from it

- use multi-agent only when the task is worth the token cost and splits into independent parts, and Anthropic names most coding tasks as a weaker fit
- write each subagent task like a brief to a colleague, because vague tasks gave Anthropic duplicated work and gaps
- start evaluating with about 20 real queries and an LLM judge, then add human testing for what the judge misses

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [C30 Chatbot vs copilot vs agent](../which-one-to-choose/30-chatbot-vs-copilot-vs-agent.md) | Next: [P2 How contextual retrieval improves RAG](./02-how-contextual-retrieval-improves-rag.md)

Related: [6.7 Multi-agent systems: planner, workers and reviewer](../concepts/06-agents-and-tools/06-07-multi-agent-systems-planner-workers-and-reviewer.md), [C5 Single agent vs multi-agent](../which-one-to-choose/05-single-agent-vs-multi-agent.md), [U14 How a deep research agent plans, searches and writes](../under-the-hood/14-how-a-deep-research-agent-plans-searches-and-writes.md)

Go deeper: [Multi-agent systems](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems)
