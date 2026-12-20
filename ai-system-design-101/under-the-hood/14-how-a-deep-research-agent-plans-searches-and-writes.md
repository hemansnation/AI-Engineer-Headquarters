# U14 How a deep research agent plans, searches and writes

The general loop behind research agents that run many searches and write a long report.

[DIAGRAM: a lead agent writing a plan, sending sub-questions to parallel search workers, each worker searching and reading in a loop, notes flowing back, the lead checking for gaps and searching again, then writing a report with citations.]

You are following one research request through the general pattern that deep research features use.

Each product's internals differ and aren't fully published, though Anthropic has written about its own system (see P1).

## Step by step

1. the agent may ask a clarifying question, then writes a research plan with sub-questions
2. it searches for each sub-question, often in parallel and sometimes through sub-agents with their own context
3. it reads the results, keeps notes with their sources and decides what is still missing
4. it searches again for those gaps until the plan is covered or a budget for time or tool calls runs out
5. it combines the notes into an outline
6. it writes the report and attaches citations to the claims
7. some systems run a final pass that checks citations against the sources

## Why it matters

This is an agent loop that runs for minutes with many tool calls, so cost, latency and stopping rules matter as much as the model.

The notes don't fit in one context window, so these systems keep findings outside the context, in files, notes or sub-agent summaries, and pass only what the writing step needs.

## What breaks in production

- the agent stopping early because the first searches looked good enough, so whole parts of the question are missing
- many sources repeating one original claim, counted as independent evidence
- a citation attached to the wrong claim when notes from different searches were merged

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U13 How AI web search with citations works](./13-how-ai-web-search-with-citations-works.md) | Next: [U15 How a coding agent reads a repo, edits code and runs tests](./15-how-a-coding-agent-reads-a-repo-edits-code-and-runs-tests.md)

Related: [P1 How Anthropic built a multi-agent research system](../inside-real-ai-products/01-how-anthropic-built-a-multi-agent-research-system.md), [6.7 Multi-agent systems: planner, workers and reviewer](../concepts/06-agents-and-tools/06-07-multi-agent-systems-planner-workers-and-reviewer.md), [6.10 Loop limits and agent cost](../concepts/06-agents-and-tools/06-10-loop-limits-and-agent-cost.md)

Go deeper: [Agentic RAG](https://www.masterdexter.io/learn/retrieval-and-rag/agentic-rag)
