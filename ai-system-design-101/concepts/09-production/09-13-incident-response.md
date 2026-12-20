# 9.13 Incident response

What to do when your AI feature starts giving bad, slow or harmful answers in production.

[DIAGRAM: an alert or a user report leading to triage, a kill switch or fallback to contain the damage, traces to find the cause, a fix checked on the eval set, and the failing cases added back to the eval set.]

AI incidents include the usual ones, like a provider outage or a latency spike, but also ones where every service is up and the answers are wrong, like a retrieval index returning old documents or an agent sending emails it shouldn't.

Many of these are reported by users before any alert fires, so make it easy to report a bad answer and send those reports to someone who acts on them.

The first step is to limit the damage, so prepare your switches before you need them: turn a feature off, move to a fallback model, disable one tool, or pause an agent's write actions.

Then use traces to find what changed, because the cause is often a prompt edit, a model update, new data in the index or a new kind of input.

After the fix, add the failing requests to your eval set, so the same problem is caught before the next release.

If the incident exposed user data or took actions on behalf of users, your audit logs tell you who was affected.

## What breaks in production

- no kill switch, so turning the feature off needs a full deploy
- the cause can't be found because the prompt version was never logged
- the same incident comes back after the next model update

## Try it

Write down how you would turn off your AI feature in under 5 minutes, and test it once in staging.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.12 Rollouts and model upgrades](./09-12-rollouts-and-model-upgrades.md) | Next: [9.14 Scaling from 10 to 10000 users](./09-14-scaling-from-10-to-10000-users.md)

Related: [9.10 Observability and tracing](./09-10-observability-and-tracing.md), [8.10 Audit logs](../08-guardrails-and-security/08-10-audit-logs.md), [P17 How Razorpay's multi-agent system finds the root cause of incidents](../../inside-real-ai-products/17-how-razorpay-s-multi-agent-system-finds-the-root-cause-of-incidents.md)

Go deeper: [Incident response](https://www.masterdexter.io/learn/llmops/incident-response)
