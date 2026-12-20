# P12 How DoorDash answers delivery-driver support with RAG and guardrails

Source: [DoorDash Engineering blog, Path to high-quality LLM-based Dasher support automation](https://careersatdoordash.com/blog/large-language-modules-based-dasher-support-automation/)

How DoorDash answers delivery drivers with RAG, checks each answer with a guardrail, and watches quality with an LLM judge.

[DIAGRAM: a Dasher conversation summarized into an issue, a search for similar resolved cases and their knowledge base articles, an LLM drafting a reply, a 2-tier guardrail (similarity check, then LLM evaluator) that passes the reply or hands off to a human agent, and an LLM judge scoring sampled transcripts.]

## Problem

Dashers need quick help during a delivery, and DoorDash's flow-based automation resolved only a small subset of issues.

Its knowledge base articles were hard to find, slow to read and available only in English.

## What they built

1. RAG that turns the conversation into an issue summary, finds similar resolved cases and writes the reply from their knowledge base articles
2. a 2-tier guardrail: a cheap semantic similarity check between the reply and article segments, then an LLM evaluator for groundedness, coherence and policy compliance, called only when the first check flags the reply
3. a human agent as the fallback when a reply fails
4. an LLM judge plus regex rules that monitor 5 quality aspects, including retrieval correctness and response accuracy, calibrated by humans reviewing sampled transcripts
5. Promptfoo tests that run on every prompt change and block prompts that fail

DoorDash reports the guardrail reduced overall hallucinations by 90% and potentially severe compliance issues by 99%.

## What you can take from it

- run a cheap check on every answer and the expensive LLM check only on the ones it flags, which is how DoorDash kept cost and latency down
- give the bot a safe exit to a human when a check fails
- turn each failure you find into a prompt test, so it can't come back unnoticed

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P11 How Michelangelo moved from predictive ML to generative AI](./11-how-michelangelo-moved-from-predictive-ml-to-generative-ai.md) | Next: [P13 How DoorDash tests its chatbot with a simulator](./13-how-doordash-tests-its-chatbot-with-a-simulator.md)

Related: [8.3 Output guardrails](../concepts/08-guardrails-and-security/08-03-output-guardrails.md), [7.10 Evals in CI: blocking a bad release](../concepts/07-evals/07-10-evals-in-ci-blocking-a-bad-release.md), [5.15 Why RAG answers go wrong](../concepts/05-retrieval-and-rag/05-15-why-rag-answers-go-wrong.md)

Go deeper: [Customer support assistant reference architecture](https://www.masterdexter.io/learn/ai-system-design/reference/customer-support-assistant)
