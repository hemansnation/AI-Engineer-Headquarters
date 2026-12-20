# 8.6 PII and data leakage

Where personal data can leak in an AI system and how to keep it in.

[DIAGRAM: personal data entering through user messages, files and retrieved documents, and the places it can leak (the model provider, traces and logs, eval sets, a shared cache or memory that answers another user), each with a mask or access check in front of it.]

Personal data, like names, phone numbers, addresses and account details, enters an AI system through user messages, uploaded files, retrieved documents and tool results.

From there it can leak in places a normal web app doesn't have.

It goes to the model provider, so check the provider's terms on retention and training, and whether regulated data needs a specific region or contract.

It gets stored in traces, logs and eval sets, often with wider access than your production database.

It can come back in an answer to a different user, through a shared cache, a shared memory store or retrieval without access checks.

So decide what the model needs to see, and mask or remove the rest before the call, for example replacing a card number with a token that your code maps back later.

Scan outputs for personal data the user shouldn't get, keep memory and caches separated per user, and give traces access control and a retention limit.

## What breaks in production

- a semantic cache that returns one customer's answer, with their details, to another customer
- support transcripts with full card numbers copied into an eval set shared with a vendor
- a memory feature that stores a user's health details because they mentioned them once

## Try it

Search one day of your traces for email addresses and phone numbers, and list every place that data is stored after the request ends.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [8.5 Prompt injection: direct and indirect](./08-05-prompt-injection-direct-and-indirect.md) | Next: [8.7 Agent permissions and sandboxing](./08-07-agent-permissions-and-sandboxing.md)

Related: [4.5 Per-user memory and privacy](../04-context-and-memory/04-05-per-user-memory-and-privacy.md), [8.8 Access control in RAG](./08-08-access-control-in-rag.md), [8.10 Audit logs](./08-10-audit-logs.md)

Go deeper: [Data leakage and PII](https://www.masterdexter.io/learn/security-and-governance/data-leakage-and-pii)
