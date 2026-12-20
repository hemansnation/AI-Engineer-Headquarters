# P17 How Razorpay's multi-agent system finds the root cause of incidents

Source: [Razorpay engineering on DEV, Project Viveka: a multi-agent AI that does root cause analysis in under 90 seconds](https://dev.to/razorpaytech/project-viveka-a-multi-agent-ai-that-does-root-cause-analysis-in-under-90-seconds-4g44)

How a supervisor agent sends specialist agents to check logs, metrics and Kubernetes in parallel and posts a root cause summary under the alert.

[DIAGRAM: an alert reaching a supervisor agent that reads the runbook, sends Kubernetes, AWS, logs and metrics agents out in parallel, collects their evidence in a shared memory, and posts a root cause summary to a Slack thread.]

## Problem

Razorpay's post says engineers spent 20 to 40 minutes after an alert correlating dashboards, logs and Kubernetes by hand before they could start fixing anything.

## What they built

1. a supervisor agent built on LangGraph loads the service's information and the matching alert runbook through RAG
2. the supervisor turns the runbook into a prioritized list of checks
3. specialist agents for Kubernetes, AWS and Coralogix logs, plus a PromQL tool for metrics, run in parallel, each with a timeout
4. each agent writes structured evidence (what it checked, what it found, a confidence level) to a shared memory
5. the supervisor builds a timeline, scores hypotheses and posts the root cause, the evidence and suggested actions in a Slack thread under the alert

Razorpay reports that investigations now finish in about 90 seconds for most alerts and that mean time to investigate dropped by about 80%, but the post doesn't say how these numbers were measured.

## What you can take from it

- run independent checks in parallel with timeouts, so the total time depends on the slowest check and not the sum of all of them
- have each agent return structured evidence instead of free text, so the final step reasons over facts it can cite
- start from your existing runbooks, because they already list the checks an engineer would run

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P16 How Swiggy built a support agent](./16-how-swiggy-built-a-support-agent.md) | Next: [P18 How Notion runs vector search](./18-how-notion-runs-vector-search.md)

Related: [6.7 Multi-agent systems: planner, workers and reviewer](../concepts/06-agents-and-tools/06-07-multi-agent-systems-planner-workers-and-reviewer.md), [9.13 Incident response](../concepts/09-production/09-13-incident-response.md), [C5 Single agent vs multi-agent](../which-one-to-choose/05-single-agent-vs-multi-agent.md)

Go deeper: [Multi-agent systems](https://www.masterdexter.io/learn/agents-and-tool-use/multi-agent-systems)
