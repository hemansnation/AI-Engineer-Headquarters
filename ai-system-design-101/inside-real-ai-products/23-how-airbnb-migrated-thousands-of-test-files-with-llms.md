# P23 How Airbnb migrated thousands of test files with LLMs

Source: [Airbnb Tech Blog, Accelerating large-scale test migration with LLMs](https://medium.com/airbnb-engineering/accelerating-large-scale-test-migration-with-llms-9565c208023b), also covered by [InfoQ](https://www.infoq.com/news/2025/03/airbnb-llm-test-migration/)

How Airbnb moved about 3500 React test files from Enzyme to React Testing Library with a step-by-step LLM pipeline and retries.

[DIAGRAM: one test file moving through 4 steps (refactor, fix Jest, fix lint, fix TypeScript), each with a check that either passes the file forward or sends its errors back to the LLM for another attempt.]

## Problem

Airbnb needed to convert about 3500 test files while keeping what each test checked and its code coverage, and it had estimated the work at 1.5 years of engineering time by hand.

## What they built

1. each file moves through steps (refactor to RTL, fix Jest failures, fix lint, fix TypeScript errors) and only moves forward when the step's check passes
2. a failing step is retried with the validation errors and the latest version of the file in the prompt
3. for hard files, prompts grew to 40000 to 100000 tokens with up to 50 related files
4. for files that still failed, the team sampled 5 to 10 failures, fixed the prompt or script, and reran all remaining files

Airbnb reports that the first run migrated 75% of files in 4 hours, 4 days of this tuning reached 97%, the rest were fixed by hand, and the whole migration took 6 weeks.

The post says the main gain came from choosing the right related files, not from perfecting the prompt wording.

## What you can take from it

- split the task into steps with a check for each, so you can see where files fail and rerun only that step
- send the check's errors into the next attempt instead of retrying with the same prompt
- stop automating when more retries stop helping, and finish the last few files by hand

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P22 How Spotify's background coding agent Honk opens pull requests](./22-how-spotify-s-background-coding-agent-honk-opens-pull-requests.md) | Next: [P24 How Perplexity's answer engine searches the web](./24-how-perplexity-s-answer-engine-searches-the-web.md)

Related: [9.9 Batch processing millions of prompts](../concepts/09-production/09-09-batch-processing-millions-of-prompts.md), [6.11 When a tool fails: retries and recovery](../concepts/06-agents-and-tools/06-11-when-a-tool-fails-retries-and-recovery.md), [C4 Workflow vs agent](../which-one-to-choose/04-workflow-vs-agent.md)

Go deeper: [Coding agents](https://www.masterdexter.io/learn/agents-and-tool-use/coding-agents)
