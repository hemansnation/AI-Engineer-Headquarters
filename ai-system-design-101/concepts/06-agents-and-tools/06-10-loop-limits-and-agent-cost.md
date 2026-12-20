# 6.10 Loop limits and agent cost

How to stop an agent from running forever and spending more than the task is worth.

[DIAGRAM: an agent loop with 4 guards around it (a step counter, a token budget, a time limit and a repeated-call detector), each able to stop the run and return what it has so far.]

An agent doesn't know when it is wasting money, so a confused model can call the same tool again and again until something outside the loop stops it.

Each step also sends the whole history again, so the tokens per step grow as the run gets longer, and a run with twice the steps can cost more than twice as much.

Put hard limits in your code, a maximum number of steps, a token or cost budget per task and a time limit, and stop the run when any one of them is reached.

Also check for repeats, like the same tool called with the same input 3 times, because that usually means the agent is stuck rather than making progress.

When a limit stops the run, return what the agent has so far and say why it stopped, instead of failing silently.

Set the limits from real runs, by looking at how many steps and tokens successful tasks needed, and log the cost of every run so you can see which tasks are expensive.

Prompt caching and a smaller model for simple steps can lower the cost, but they don't replace the limits.

## What breaks in production

- a step limit that ends the run with no answer and no message to the user
- a retry inside a tool plus a retry by the agent, so one failure turns into many calls
- cost tracked only per month, so one runaway task is noticed weeks later

## Try it

Take 20 successful runs from your logs, note the highest step count and token use, and set your limits a little above those numbers.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.9 Human approval steps](./06-09-human-approval-steps.md) | Next: [6.11 When a tool fails: retries and recovery](./06-11-when-a-tool-fails-retries-and-recovery.md)

Related: [2.8 Cost of one request, one user and one month](../02-llm-calls/02-08-cost-of-one-request-one-user-and-one-month.md), [9.11 Cost monitoring](../09-production/09-11-cost-monitoring.md), [6.2 Agent loop: think, act, observe](./06-02-agent-loop-think-act-observe.md)

Go deeper: [Agent cost control](https://www.masterdexter.io/learn/agents-and-tool-use/agent-cost-control)
