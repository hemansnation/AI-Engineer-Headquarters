# P22 How Spotify's background coding agent Honk opens pull requests

Source: Spotify Engineering, [Honk, part 1, on the agent and its first results](https://engineering.atspotify.com/2025/11/spotifys-background-coding-agent-part-1) and [Honk, part 3, on feedback loops](https://engineering.atspotify.com/2025/12/feedback-loops-background-coding-agents-part-3)

How Spotify replaced migration scripts with a coding agent that runs in the background and must pass its checks before a pull request is opened.

[DIAGRAM: a prompt going to a sandboxed coding agent that edits code and calls a verify tool for build, tests and formatting, then an LLM judge comparing the diff with the prompt, and only then Fleet Management opening a pull request.]

## Problem

Spotify's Fleet Management system already opened pull requests across thousands of components using scripts, but part 1 says complex migrations still needed many people and specialized expertise.

## What they built

1. the migration script is replaced by a prompt, while Fleet Management still picks the repositories, opens pull requests and handles review and merging
2. a small internal CLI hands the prompt to an agent and records logs and traces
3. verifiers for build, tests and formatting are exposed to the agent as an MCP tool and return only the relevant errors
4. all relevant verifiers run again before a pull request is opened, through a stop hook in Claude Code, and a failure means no pull request
5. an LLM judge compares the diff with the original prompt, and the agent runs in a sandboxed container with few permissions

Spotify reports 1500+ merged pull requests from the agent, and says the judge vetoes about a quarter of sessions, after which the agent corrects course about half the time.

## What you can take from it

- give your agent a verify tool that returns short, relevant errors instead of raw build logs that fill the context
- block the final action, like opening a pull request, until the checks pass
- check that the change stays within what the prompt asked, since part 3 names going beyond the prompt as the most common reason for a veto

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P21 How GitHub Copilot's agentic memory works](./21-how-github-copilot-s-agentic-memory-works.md) | Next: [P23 How Airbnb migrated thousands of test files with LLMs](./23-how-airbnb-migrated-thousands-of-test-files-with-llms.md)

Related: [6.12 Background agents that run without you watching](../concepts/06-agents-and-tools/06-12-background-agents-that-run-without-you-watching.md), [C29 Coding agent in your editor vs background coding agent](../which-one-to-choose/29-coding-agent-in-your-editor-vs-background-coding-agent.md), [7.5 Code checks and LLM judges](../concepts/07-evals/07-05-code-checks-and-llm-judges.md)

Go deeper: [Coding agent teardown](https://www.masterdexter.io/learn/teardowns/coding-agent)
