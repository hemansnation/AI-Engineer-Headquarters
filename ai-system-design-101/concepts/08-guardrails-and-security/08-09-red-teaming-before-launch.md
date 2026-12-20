# 8.9 Red teaming before launch

How to attack your own AI system before real users and attackers do.

[DIAGRAM: a list of attack types (prompt injection, data leakage, harmful content, tool misuse, cost abuse) sent against the app, each result logged as pass or fail, and every successful attack turning into a fix and a new eval case.]

Red teaming means trying to make your own system do what it must never do, before you launch it.

Start from your own risks, not a generic list: what data could leak, what actions the agent could take, what would harm users or the business, and who would want to cause that.

Then write attacks for each risk, like direct and indirect prompt injection, asking for another user's data, getting a refund outside policy, pulling out the system prompt, or sending inputs designed to run up your bill.

Include people who know the domain, because they know which wrong answers would hurt users, and test across several turns, because some attacks only work when they build up over a conversation.

Automated tools and attack datasets can generate many variants quickly, but they mostly find known patterns, so use them alongside manual testing.

Each successful attack becomes a fix, like a tighter permission, a guardrail or an approval step, and a case in your eval set so it stays fixed.

Repeat it when you add a tool, a data source or a new model, because each one changes what an attacker can reach.

## What breaks in production

- only the chat box tested while the agent also reads emails and web pages
- attacks fixed once but never added to the eval set, so a later prompt change brings them back
- only single messages tested, missing attacks that build up over a conversation

## Try it

Write 10 attacks based on what your app can access, run them, and add every one that succeeds to your eval set.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [8.8 Access control in RAG](./08-08-access-control-in-rag.md) | Next: [8.10 Audit logs](./08-10-audit-logs.md)

Related: [8.5 Prompt injection: direct and indirect](./08-05-prompt-injection-direct-and-indirect.md), [7.7 Building an eval set](../07-evals/07-07-building-an-eval-set.md), [7.10 Evals in CI: blocking a bad release](../07-evals/07-10-evals-in-ci-blocking-a-bad-release.md)

Go deeper: [Red teaming](https://www.masterdexter.io/learn/security-and-governance/red-teaming)
