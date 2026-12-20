# U15 How a coding agent reads a repo, edits code and runs tests

The loop a coding agent runs to change your code and check its own work.

[DIAGRAM: a task going into the agent loop, the agent searching and reading files in the repo, editing them, running tests in a sandbox, reading the failures and editing again, then showing a diff for review.]

You are following one task, like fixing a failing test, through the loop most coding agents run: read, edit, run and read the result.

## Step by step

1. the agent loads the task and any project instructions file that says how to build and test the repo
2. it searches the repo with tools like grep, file listing or a code index, and reads only the files it needs
3. it edits files, usually with a tool that replaces exact text or applies a diff
4. it runs the tests, the build or a linter through a shell tool, ideally inside a sandbox
5. it reads the output, and if something fails, it goes back to reading and editing
6. it stops when the checks pass, a step limit is reached or it needs a decision from you
7. it shows the diff or opens a pull request for a human to review

## Why it matters

Tests and the build are how the agent finds out its edit was wrong, so a repo with fast, clear checks gives it something to correct itself against.

[ADD: Himanshu's example of a change a coding agent made that he had to check or fix]

## What breaks in production

- the agent changing a test so it passes instead of fixing the code
- an edit that passes the tests it ran but breaks a part of the repo it never tested
- shell access without a sandbox, so a wrong command deletes files or uses real credentials

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U14 How a deep research agent plans, searches and writes](./14-how-a-deep-research-agent-plans-searches-and-writes.md) | Next: [U16 How a computer-use agent sees the screen and clicks](./16-how-a-computer-use-agent-sees-the-screen-and-clicks.md)

Related: [C29 Coding agent in your editor vs background coding agent](../which-one-to-choose/29-coding-agent-in-your-editor-vs-background-coding-agent.md), [8.7 Agent permissions and sandboxing](../concepts/08-guardrails-and-security/08-07-agent-permissions-and-sandboxing.md), [6.2 Agent loop: think, act, observe](../concepts/06-agents-and-tools/06-02-agent-loop-think-act-observe.md)

Go deeper: [Coding agents](https://www.masterdexter.io/learn/agents-and-tool-use/coding-agents)
