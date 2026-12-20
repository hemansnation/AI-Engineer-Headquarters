# P8 How Uber's GenAI Gateway sits in front of every LLM call

Source: [Uber Engineering blog, GenAI Gateway](https://www.uber.com/blog/genai-gateway/)

Why Uber put one service between every team and every LLM provider.

[DIAGRAM: many internal services calling one GenAI Gateway through an OpenAI-style API, the gateway handling auth, PII redaction, metrics and audit logs, then routing to OpenAI, Vertex AI or Uber-hosted models, with redacted values restored in the response.]

## Problem

Uber had identified more than 60 LLM use cases, and teams were integrating LLMs in different ways, which Uber describes as inefficient and redundant.

## What they built

1. a Go service, built by the Michelangelo team, that mirrors the OpenAI API, so teams write code as if they use the OpenAI client and tools like LangChain keep working
2. one interface to OpenAI, Vertex AI and Uber-hosted models
3. a PII redactor that swaps sensitive values for typed placeholders before a request leaves Uber, and puts the real values back in the response
4. authentication, metrics for alerting, and audit logs used for cost attribution, security audits and quality evaluation
5. a security review of each use case before it gets gateway access

Uber reported close to 30 customer teams and 16 million queries a month, with a peak of 25 queries per second, in its July 2024 post.

Uber also notes that redaction adds latency and can affect result quality.

## What you can take from it

- once 2 or more teams call LLMs, a gateway gives you one place for keys, logs, cost and data rules
- matching an API shape your teams already use lets them keep their SDKs and frameworks
- test redaction on real prompts, because a placeholder can change what the model answers

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P7 How Uber's QueryGPT writes SQL from a question](./07-how-uber-s-querygpt-writes-sql-from-a-question.md) | Next: [P9 How Uber improved RAG with agents](./09-how-uber-improved-rag-with-agents.md)

Related: [9.6 LLM gateway](../concepts/09-production/09-06-llm-gateway.md), [8.6 PII and data leakage](../concepts/08-guardrails-and-security/08-06-pii-and-data-leakage.md), [P11 How Michelangelo moved from predictive ML to generative AI](./11-how-michelangelo-moved-from-predictive-ml-to-generative-ai.md)

Go deeper: [Model routing and gateways](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways)
