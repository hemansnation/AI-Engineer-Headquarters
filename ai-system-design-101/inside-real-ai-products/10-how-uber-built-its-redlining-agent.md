# P10 How Uber built its legal redlining agent for contract negotiations

Source: [Uber Engineering blog, Building Uber's redlining agent](https://www.uber.com/blog/building-ubers-redlining-agent)

How Uber built a Microsoft Word add-in that suggests how to answer a counterparty's contract changes, with a lawyer deciding every suggestion.

[DIAGRAM: a lawyer's contract in Word sending redlined clauses to a LangGraph workflow that runs intent detection, risk assessment and policy lookup in parallel, checks a lawyer-maintained rules engine and an index of past lawyer decisions, and returns accept, reject or modify suggestions with draft comments for the lawyer to approve.]

## Problem

Uber negotiates thousands of contracts a year, and reviewing each counterparty's redlines was slow, repetitive and often held up deals and launches.

Many clauses and redlines recur, which suggested the work had a structure that could be automated.

## What they built

1. a first RAG version over legal playbooks, which matched poorly, got the tone wrong and generalized badly
2. a feedback loop that stores lawyers' decisions, edits and comments and retrieves similar past ones as few-shot examples, weighted toward recent ones
3. a tone prompt whose content lawyers write and engineers structure
4. for modify decisions, drafted counter-language from past feedback and a rules database that lawyers maintain, with a deterministic rules engine as a hard guardrail on strict matches
5. LLM judge evals for retrieved-context quality and rule adherence, plus a labelled dataset to catch regressions

Uber reports an over 20% reduction in average contract review time and 91% accuracy in AI-generated decisions, and the post doesn't say how the 91% was measured.

## What you can take from it

- put hard rules in code and leave the negotiable calls to the model and past feedback
- let domain experts own the prompt content that controls tone
- store every human accept, reject and edit, because those decisions become examples and test data

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P9 How Uber improved RAG with agents](./09-how-uber-improved-rag-with-agents.md) | Next: [P11 How Michelangelo moved from predictive ML to generative AI](./11-how-michelangelo-moved-from-predictive-ml-to-generative-ai.md)

Related: [6.9 Human approval steps](../concepts/06-agents-and-tools/06-09-human-approval-steps.md), [10.2 Collecting user feedback](../concepts/10-data-and-feedback/10-02-collecting-user-feedback.md), [8.1 What guardrails are](../concepts/08-guardrails-and-security/08-01-what-guardrails-are.md)

Go deeper: [Human in the loop](https://www.masterdexter.io/learn/agents-and-tool-use/human-in-the-loop)
