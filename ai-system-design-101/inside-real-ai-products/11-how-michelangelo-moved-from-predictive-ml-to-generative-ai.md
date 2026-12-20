# P11 How Michelangelo moved from predictive ML to generative AI

Source: [Uber Engineering blog, From predictive to generative: how Michelangelo accelerates Uber's AI journey](https://eng.uber.com/blog/from-predictive-to-generative-ai/)

How Uber extended its existing ML platform to support LLMs instead of building a separate one.

[DIAGRAM: Michelangelo's control plane, offline data plane for training, evaluation and batch jobs, and online data plane for serving, with the generative AI additions on top: GenAI Gateway, model catalog, LLM evaluation framework and prompt engineering toolkit.]

## Problem

Michelangelo has run Uber's predictive ML since 2016, for tasks like ETA, rider-driver matching and fraud detection, and Uber reports more than 5K models in production.

From 2023, teams also needed LLMs, both third-party and hosted in-house, with the same control over cost, safety and quality.

## What they built

1. the GenAI Gateway, one interface to external and in-house LLMs with logging, cost guardrails, safety policies and PII redaction
2. a model catalog of third-party and open-source LLMs, with workflows to fine-tune or deploy them
3. an LLM evaluation framework that compares in-house, prompted and fine-tuned approaches across iterations
4. a prompt engineering toolkit with templates stored under version control and code review
5. a Ray-based LLM trainer with Hugging Face integration, and DeepSpeed for models too large for one GPU's memory

## What you can take from it

- if you already run an ML platform, add LLM support to it, so models, prompts and costs are managed in one place
- put prompts under the same version control and review as code
- use the heavier model only when it fits the problem, since Uber notes XGBoost beat deep learning in several of its cases on both performance and cost

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P10 How Uber built its legal redlining agent for contract negotiations](./10-how-uber-built-its-redlining-agent.md) | Next: [P12 How DoorDash answers delivery-driver support with RAG and guardrails](./12-how-doordash-answers-delivery-driver-support-with-rag-and-guardrails.md)

Related: [P8 How Uber's GenAI Gateway sits in front of every LLM call](./08-how-uber-s-genai-gateway-sits-in-front-of-every-llm-call.md), [9.6 LLM gateway](../concepts/09-production/09-06-llm-gateway.md), [3.7 Prompt versioning](../concepts/03-prompts-and-structured-output/03-07-prompt-versioning.md)

Go deeper: [LLM systems architecture](https://www.masterdexter.io/learn/ai-system-design/llm-systems-architecture)
