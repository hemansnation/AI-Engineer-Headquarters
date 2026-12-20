# P3 How Anthropic thinks about context for agents

Source: [Anthropic engineering blog, Effective context engineering for AI agents](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents)

Why an agent's context is a limited budget, and the techniques Anthropic uses to keep it small and useful.

[DIAGRAM: an agent's context window holding the system prompt, tools, examples and message history, with arrows for files loaded just in time, old turns compacted into a summary, notes written to a file outside the window, and subagents returning short summaries.]

## Problem

As the context grows, the model gets worse at recalling what is in it, which Anthropic calls context rot, so every token you add spends part of a limited attention budget.

An agent makes this harder, because each loop adds tool results and messages.

## What they built

Anthropic describes context engineering as finding the smallest set of high-signal tokens for each step, and recommends:

1. a system prompt at the right altitude, specific enough to guide the model without hardcoded if-else rules
2. a small set of tools with little overlap and token-efficient outputs
3. a few canonical examples instead of a long list of edge-case rules
4. just-in-time retrieval, where the agent keeps file paths or queries and loads data when it needs it, as Claude Code does with glob and grep
5. for long tasks, compaction (summarize and continue), structured notes kept outside the context, and subagents that return condensed summaries

## What you can take from it

- start with a minimal prompt and add instructions only for failures you have seen
- if 2 of your tools could answer the same request, merge or rename them before adding more
- pick the long-task technique by task type: compaction for long back-and-forth, notes for work with milestones, subagents for parallel research

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P2 How contextual retrieval improves RAG](./02-how-contextual-retrieval-improves-rag.md) | Next: [P4 How Shopify built Sidekick, an agent for merchants](./04-how-shopify-built-sidekick-an-agent-for-merchants.md)

Related: [4.1 Context engineering: what goes into each call](../concepts/04-context-and-memory/04-01-context-engineering-what-goes-into-each-call.md), [C3 Prompt engineering vs context engineering](../which-one-to-choose/03-prompt-engineering-vs-context-engineering.md), [4.6 Context budget: what to cut first](../concepts/04-context-and-memory/04-06-context-budget-what-to-cut-first.md)

Go deeper: [Context engineering](https://www.masterdexter.io/learn/prompt-and-context-engineering/context-engineering)
