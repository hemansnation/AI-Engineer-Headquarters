# 1.2 AI system design vs classic system design

What carries over from classic system design, and what is new when one component can give a different answer each time.

[DIAGRAM: 2 stacks side by side, a classic web service and an AI app, with the shared parts (load balancer, API, database, queue, cache) in one colour and the new parts (model, context building, retrieval, evals, guardrails) in another.]

Everything you know from classic system design still applies, because an AI app still has APIs, databases, queues, caches, load balancers and rate limits.

What changes is that one component, the model, is probabilistic, so the same input can give a different output, and a response can look correct and still be wrong.

In a classic service you test that a function returns the expected value, but with a model you need evals that check many outputs against criteria, and you run them again after every prompt or model change.

Cost moves too, since you pay per token for each request instead of mostly paying for servers, so a long prompt or an agent that loops can change your bill more than a rise in traffic does.

Latency changes, because a model can take seconds to answer, so streaming, timeouts and async jobs become design decisions from the start.

And new risks appear, like prompt injection, where text inside a document or a web page tries to give the model instructions.

## What breaks in production

- unit tests that pass while answer quality drops after a model upgrade
- capacity planned on requests per second, when tokens per request is what grew
- model output treated as trusted input by the next system it reaches

## Try it

Take one service you have built, add an LLM step to it on paper, and list what you would now need to test, monitor and limit that you didn't before.

---

Part 1: Concepts > Start here | Last checked: December 2026

Previous: [1.1 What is AI system design?](./01-01-what-is-ai-system-design.md) | Next: [1.3 Anatomy of an AI app: from user request to answer](./01-03-anatomy-of-an-ai-app-from-user-request-to-answer.md)

Related: [2.5 Why the same prompt gives different answers](../02-llm-calls/02-05-why-the-same-prompt-gives-different-answers.md), [7.1 Why benchmark scores don't tell you if your app works](../07-evals/07-01-why-benchmark-scores-don-t-tell-you-if-your-app-works.md), [8.5 Prompt injection: direct and indirect](../08-guardrails-and-security/08-05-prompt-injection-direct-and-indirect.md)

Go deeper: [Non-functional requirements](https://www.masterdexter.io/learn/ai-system-design/non-functional-requirements)
