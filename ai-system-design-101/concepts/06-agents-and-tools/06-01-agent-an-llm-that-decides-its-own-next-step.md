# 6.1 Agent: an LLM that decides its own next step

What makes a system an agent, and how to tell when you don't need one.

[DIAGRAM: a workflow drawn as fixed boxes in a line next to an agent drawn as a model in a loop, choosing between 3 tools and a finish exit.]

In a workflow, you write the steps in code, and the model handles one step inside it, like classifying a ticket or writing a summary.

In an agent, the model decides the next step itself, which tool to call, with what input, and when the task is finished.

That freedom helps when you can't know the steps in advance, for example a support request where the agent has to look up the order, check the refund policy and then decide whether it needs more information from the customer.

But every decision the model makes is a place where it can choose wrong, so an agent is harder to test, slower and more expensive than a workflow doing the same job.

If a Python script or a fixed workflow solves the problem, don't add an agent.

Start with the workflow, and give a decision to the model only when you can show that fixed code can't handle the cases you see in real requests.

[ADD: Himanshu's example of a client request where a script or a fixed workflow was enough instead of an agent]

## What breaks in production

- an agent built for a task with 3 fixed steps, so on some requests it skips one of them
- no clear finish condition, so the agent keeps calling tools after it already has the answer
- nobody can explain why the agent took a step, because its steps were never logged

## Try it

Write down the steps your agent took on 10 real requests, and check how many followed the same path, because those requests could run as a workflow.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [5.15 Why RAG answers go wrong](../05-retrieval-and-rag/05-15-why-rag-answers-go-wrong.md) | Next: [6.2 Agent loop: think, act, observe](./06-02-agent-loop-think-act-observe.md)

Related: [C4 Workflow vs agent](../../which-one-to-choose/04-workflow-vs-agent.md), [6.2 Agent loop: think, act, observe](./06-02-agent-loop-think-act-observe.md), [C30 Chatbot vs copilot vs agent](../../which-one-to-choose/30-chatbot-vs-copilot-vs-agent.md)

Go deeper: [Workflows vs agents](https://www.masterdexter.io/learn/agents-and-tool-use/workflows-vs-agents)
