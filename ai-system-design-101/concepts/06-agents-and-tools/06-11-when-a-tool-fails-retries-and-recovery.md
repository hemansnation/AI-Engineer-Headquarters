# 6.11 When a tool fails: retries and recovery

What your agent should do when a tool times out, returns an error or returns nothing.

[DIAGRAM: a tool call failing and splitting into 2 paths, a temporary error retried in code with a growing wait, and a permanent error returned to the model as a clear message so it can choose another step.]

Tools fail often in production, an API times out, a rate limit is hit, a record doesn't exist or the input was wrong.

These fall into 2 kinds, and each needs different handling.

Temporary errors, like timeouts and rate limits, should be retried in your code with a wait that grows between tries, without involving the model.

Permanent errors, like a missing record or an invalid input, should go back to the model as the tool result, with a message that says what went wrong and what it can try, for example no order found with ID 1182, ask the user to confirm the order number.

Never let a failed call look like success, like an empty result after a timeout that the model reads as there are no orders.

For write actions, send an idempotency key, so a retried payment or email isn't repeated when the first call went through but its response was lost.

If the same tool keeps failing, stop the run and report it, instead of letting the model try workarounds you never planned for.

## What breaks in production

- a timeout retried by the agent, which sends the same email 3 times
- an exception that crashes the loop instead of reaching the model
- an error message like 500 internal error, so the model has nothing to act on

## Try it

Make each of your tools fail on purpose, once with a timeout and once with bad input, and check what your agent does in each case.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.10 Loop limits and agent cost](./06-10-loop-limits-and-agent-cost.md) | Next: [6.12 Background agents that run without you watching](./06-12-background-agents-that-run-without-you-watching.md)

Related: [2.7 Rate limits, retries and timeouts](../02-llm-calls/02-07-rate-limits-retries-and-timeouts.md), [9.7 Fallback chain](../09-production/09-07-fallback-chain.md), [7.9 Evaluating agents step by step](../07-evals/07-09-evaluating-agents-step-by-step.md)

Go deeper: [Agent state and recovery](https://www.masterdexter.io/learn/agents-and-tool-use/agent-state-and-recovery)
