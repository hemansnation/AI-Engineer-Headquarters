# 8.10 Audit logs

How to record who did what through your AI system so you can answer questions later.

[DIAGRAM: user requests and agent actions writing entries to an append-only audit log (user, time, data accessed, tool called, arguments, approval, result), kept separate from the debug traces.]

An audit log is a record of who did what, when and with which data, kept so you can answer questions later from security, compliance or a customer.

It is different from a trace, which is built for debugging and may be sampled or deleted after a short time, while an audit log should hold every important action for as long as your rules require.

For an AI system, log the user and their permissions, the documents retrieved for them, every tool call with its arguments and result, every approval with the person who gave it, and the model and prompt version used.

When an agent acts for a user, record both, so you can tell what the user asked for and what the agent decided to do.

Make the log append-only and restrict who can read it, because it holds sensitive data itself and is only useful if nobody can quietly change it.

Check what your industry requires you to log and for how long, and whether data protection rules limit how long you may keep the personal data inside it.

## What breaks in production

- an email sent by an agent through a shared service account, so the log can't say which user started it
- audit entries that store full retrieved documents, creating another copy of sensitive data
- logs that application admins can edit or delete

## Try it

Pick one action your agent can take, and check whether your logs can tell you who triggered it last week, what data it used and who approved it.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [8.9 Red teaming before launch](./08-09-red-teaming-before-launch.md) | Next: [9.1 Notebook to production checklist](../09-production/09-01-notebook-to-production-checklist.md)

Related: [7.2 Traces: recording what happened on each request](../07-evals/07-02-traces-recording-what-happened-on-each-request.md), [9.10 Observability and tracing](../09-production/09-10-observability-and-tracing.md), [8.7 Agent permissions and sandboxing](./08-07-agent-permissions-and-sandboxing.md)

Go deeper: [Audit logs](https://www.masterdexter.io/learn/security-and-governance/audit-logs)
