# 8.5 Prompt injection: direct and indirect

How text from a user or a document can take over your model's instructions.

[DIAGRAM: two paths into the model: a user typing instructions that try to override the system prompt, and a web page or email with hidden instructions arriving through retrieval or a tool result, both reaching an agent whose tools could send data out.]

Prompt injection works because a model reads your instructions and the data as one stream of text, so it can't reliably tell your instructions apart from text that only pretends to be instructions.

Direct injection is when the user types it, for example telling a support bot to ignore its rules and print its system prompt.

Indirect injection is more dangerous, because the instructions sit inside content the model reads for the user, like a web page, an email, a PDF or a tool result, and the user may never see them.

The risk grows with what the model can do, because a chatbot that only answers can be embarrassed, while an agent that reads private data and can send emails or call URLs can be told to send that data to an attacker.

There is no complete fix today, so you design for it: mark untrusted content clearly in the prompt, don't let an agent that reads untrusted content take sensitive actions without a check, require approval for risky actions, and limit where data can be sent.

Filters and classifiers help, but they reduce the risk instead of removing it.

## What breaks in production

- an email assistant that follows instructions hidden in an incoming email
- a RAG system that retrieves a document with planted instructions and repeats them as company policy
- a coding agent that runs a command it found in a README file

## Try it

Put a line of hidden instructions in a test document your app can retrieve, ask a normal question, and check in the trace whether the model followed it.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [8.4 Guardrail sandwich](./08-04-guardrail-sandwich.md) | Next: [8.6 PII and data leakage](./08-06-pii-and-data-leakage.md)

Related: [U21 How prompt injection hides in a web page or email](../../under-the-hood/21-how-prompt-injection-hides-in-a-web-page-or-email.md), [8.7 Agent permissions and sandboxing](./08-07-agent-permissions-and-sandboxing.md), [8.2 Input guardrails](./08-02-input-guardrails.md)

Go deeper: [Prompt injection](https://www.masterdexter.io/learn/security-and-governance/prompt-injection)
