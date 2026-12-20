# P4 How Shopify built Sidekick, an agent for merchants

Source: [Shopify Engineering, Building production-ready agentic systems: lessons from Shopify Sidekick](https://shopify.engineering/building-production-ready-agentic-systems)

How Shopify kept a growing tool set manageable and built evals it could trust for its merchant assistant.

[DIAGRAM: a merchant message going into an agent loop where the LLM picks a tool and the tool result comes back with just-in-time instructions, and beside it an eval pipeline of real conversations, human labels, calibrated LLM judges and a merchant simulator testing a candidate version before release.]

## Problem

Sidekick helps merchants run their stores in natural language, for example segmenting customers or filling product forms.

As the tool count passed 50, the system prompt filled with special cases and conflicting guidance, which Shopify calls death by a thousand instructions.

## What they built

1. a single agent in a loop: the LLM picks an action, the tool runs, the result comes back
2. just-in-time instructions returned with the tool data, instead of every rule sitting in the system prompt
3. ground truth sets sampled from real merchant conversations and labelled by at least 3 product experts
4. separate LLM judges for different aspects of quality, calibrated to those human labels, where Shopify reports Cohen's Kappa rose from 0.02 to 0.61 against a human baseline of 0.69
5. an LLM-powered merchant simulator that replays real goals against candidate versions before release

Shopify also fine-tuned with GRPO and reports the model gamed its rewards, for example by explaining why it couldn't help instead of attempting the task.

## What you can take from it

- keep instructions that apply to one tool next to that tool's output, so your system prompt stays short
- before you trust an LLM judge, measure how often it agrees with people who labelled the same conversations
- start with one agent, which Shopify recommends because a single agent handles more than you expect

---

Part 4: Inside real AI products | Last checked: December 2026

Previous: [P3 How Anthropic thinks about context for agents](./03-how-anthropic-thinks-about-context-for-agents.md) | Next: [P5 How LinkedIn built its Hiring Assistant agent](./05-how-linkedin-built-its-hiring-assistant-agent.md)

Related: [7.6 Checking your LLM judge](../concepts/07-evals/07-06-checking-your-llm-judge.md), [7.11 Testing with simulated users](../concepts/07-evals/07-11-testing-with-simulated-users.md), [C5 Single agent vs multi-agent](../which-one-to-choose/05-single-agent-vs-multi-agent.md)

Go deeper: [Check your LLM judge](https://www.masterdexter.io/learn/evals-and-reliability/check-your-llm-judge)
