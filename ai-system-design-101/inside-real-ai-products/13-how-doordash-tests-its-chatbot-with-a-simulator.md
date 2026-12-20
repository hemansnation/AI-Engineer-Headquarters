# P13 How DoorDash tests its chatbot with a simulator

Source: [DoorDash Engineering blog, A simulation and evaluation flywheel to develop LLM chatbots at scale](https://careersatdoordash.com/blog/doordash-simulation-evaluation-flywheel-to-develop-llm-chatbots-at-scale/)

How DoorDash tests a support chatbot offline with simulated customers and calibrated LLM judges before a change reaches users.

[DIAGRAM: historical transcripts turned into test scenarios, an LLM customer simulator chatting with the real chatbot against mocked backend APIs, LLM judges labelling each conversation pass or fail, and a loop back to prompt and context changes before an A/B test.]

## Problem

DoorDash replaced decision trees with LLM chatbots, and a prompt change could fix one scenario while breaking another.

Testing in production put customers at risk, and manual testing was slow and could miss problems.

## What they built

1. test scenarios generated from historical support transcripts, each with the customer's situation and intent
2. an LLM simulator that plays the customer over many turns, pushing back and asking questions instead of following a script
3. mocked backend data such as delivery status and refund decisions, so the real chatbot runs against realistic responses
4. LLM judges that each check one narrow behaviour and return pass or fail with reasoning, calibrated against human labels using precision and recall
5. a final run on the full evaluation suite, then an A/B test, with the same evaluations monitoring production

DoorDash reports running more than 200 simulated conversations in under 5 minutes, and that a new case state layer, which structures tool history for the chatbot, cut hallucinations by 90% in simulation with the result carrying over to production.

## What you can take from it

- build your test conversations from real transcripts, not invented ones
- write one judge per failure mode, and check it against your own labels before you trust it
- mock your backend tools so you can replay the same scenario after every change

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P12 How DoorDash answers delivery-driver support with RAG and guardrails](./12-how-doordash-answers-delivery-driver-support-with-rag-and-guardrails.md) | Next: [P14 How Pinterest built text-to-SQL](./14-how-pinterest-built-text-to-sql.md)

Related: [7.11 Testing with simulated users](../concepts/07-evals/07-11-testing-with-simulated-users.md), [7.6 Checking your LLM judge](../concepts/07-evals/07-06-checking-your-llm-judge.md), [P4 How Shopify built Sidekick, an agent for merchants](./04-how-shopify-built-sidekick-an-agent-for-merchants.md)

Go deeper: [Multi-turn evals](https://www.masterdexter.io/learn/evals-and-reliability/multi-turn-evals)
