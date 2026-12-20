# 7.9 Evaluating agents step by step

How to check an agent's path, not only where it ended.

[DIAGRAM: an agent run shown as a sequence of steps (plan, tool call, tool result, next decision, final answer), with an outcome check on the real end state in the system and step checks for the right tool, valid arguments and repeated calls.]

An agent takes many steps before it answers, so checking only the final message tells you whether it failed but not where.

Start with the outcome: did the task actually get done, for example was the refund created with the right amount, which you can often check in code against the system the agent changed.

Then check the steps in the trace: did it pick the right tool, were the arguments valid, did it repeat the same call, and did it stop to ask a person when it should have.

Step checks help you find the first wrong decision, because one bad tool choice early in a run can cause every mistake after it.

Record steps, tokens and time for each run as well, because an agent that succeeds after 40 tool calls may be too slow and too expensive for your users.

Run each test case more than once, because the same agent can take a different path on the same input.

Don't require one exact path, since there is often more than one correct order of steps.

## What breaks in production

- an agent marked as passing because its last message says the task is done, while nothing changed in the system
- an eval that fails every run that took a different but correct path
- each case tested once, missing that the agent fails some runs on the same input

## Try it

Pick 10 agent tasks, check the real end state in your system after each run, and run each task 3 times to see whether the result changes.

---

Part 1: Concepts > Evals | Last checked: December 2026

Previous: [7.8 Evaluating RAG: retrieval and answer separately](./07-08-evaluating-rag-retrieval-and-answer-separately.md) | Next: [7.10 Evals in CI: blocking a bad release](./07-10-evals-in-ci-blocking-a-bad-release.md)

Related: [6.2 Agent loop: think, act, observe](../06-agents-and-tools/06-02-agent-loop-think-act-observe.md), [7.2 Traces: recording what happened on each request](./07-02-traces-recording-what-happened-on-each-request.md), [6.11 When a tool fails: retries and recovery](../06-agents-and-tools/06-11-when-a-tool-fails-retries-and-recovery.md)

Go deeper: [Evaluate agents end to end](https://www.masterdexter.io/learn/evals-and-reliability/evaluate-agents-end-to-end)
