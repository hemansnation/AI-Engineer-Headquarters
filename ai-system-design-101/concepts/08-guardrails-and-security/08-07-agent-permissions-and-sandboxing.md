# 8.7 Agent permissions and sandboxing

How to limit what an agent can do so a mistake or an attack stays small.

[DIAGRAM: an agent inside a sandbox with a short allowlist of tools, read-only access to one database, network access only to approved domains, and an approval step in front of payments, emails and deletes.]

An agent acts with whatever permissions its tools have, so a wrong decision or a prompt injection can do anything those permissions allow.

So start from the task and give the agent the least it needs: only the tools for this job, read-only access where it only reads, and credentials scoped to the current user instead of a shared admin key.

Code the agent writes or runs should execute in a sandbox, like a container or a short-lived virtual machine, with no production secrets inside and network access only to the places it needs.

Split actions by risk, so reading data can run on its own while sending emails, spending money, deleting records or changing permissions waits for a person to approve.

Set limits that your code enforces, like a maximum number of tool calls, a spending cap and a timeout, because you can't rely on the model to stop itself.

Log every tool call with its arguments, so you can see what the agent did and undo it where possible.

## What breaks in production

- an agent connected as a database user that can write to every table when it only needs to read one
- a sandbox that still has cloud credentials in its environment variables
- an approval step that asks to approve the action without showing the actual email or amount, so people approve without reading

## Try it

List every tool your agent can call, write next to each one the worst thing it could do with its current permissions, and remove one permission it doesn't need.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [8.6 PII and data leakage](./08-06-pii-and-data-leakage.md) | Next: [8.8 Access control in RAG](./08-08-access-control-in-rag.md)

Related: [12.4 Tool registry and sandbox](../12-design-patterns/12-04-tool-registry-and-sandbox.md), [6.9 Human approval steps](../06-agents-and-tools/06-09-human-approval-steps.md), [8.5 Prompt injection: direct and indirect](./08-05-prompt-injection-direct-and-indirect.md)

Go deeper: [Agent permissions and sandboxing](https://www.masterdexter.io/learn/security-and-governance/agent-permissions-and-sandboxing)
