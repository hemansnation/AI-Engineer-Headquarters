# C14 LangGraph vs CrewAI vs Microsoft Agent Framework

Which agent framework fits how much control you need and the stack your team already uses.

[DIAGRAM: 3 columns: a LangGraph graph of nodes with a checkpoint saved after each step, a CrewAI flow with a crew of role-based agents inside one step, and a Microsoft Agent Framework workflow connecting agents and functions in .NET and Python.]

LangGraph models an agent as a graph of nodes and edges over shared state, and with a checkpointer it saves that state per thread, so a run can pause at an interrupt for human input and resume later, in Python or JavaScript.

CrewAI builds crews of agents with roles, goals and tools that work through sequential or hierarchical processes, inside flows that define the steps and state around them, in Python.

Microsoft Agent Framework is the successor to Semantic Kernel and AutoGen, with agents and graph-based workflows in .NET and Python (Go is in public preview), and integrations with providers like Microsoft Foundry, Azure OpenAI, OpenAI and Anthropic.

If one agent with 2 tools is the whole job, the provider's SDK and your own loop may be all you need.

[ADD: Himanshu's example of the DevFix agent built with LangGraph]

## How they differ

| | LangGraph | CrewAI | Microsoft Agent Framework |
|---|---|---|---|
| Core idea | a graph of nodes over shared state | crews of role-based agents inside flows | agents plus graph-based workflows |
| Pause and resume | checkpointer with interrupts | flows persist and resume execution | state management for long-running and human-in-the-loop runs |
| Languages | Python, JavaScript | Python | .NET, Python, Go (preview) |

## Pick LangGraph when

- you need explicit control of each step and its state, with approvals and recovery after a crash
- you are fine writing more code up front to get that control

## Pick CrewAI when

- the problem maps naturally to agents with different roles working on one task
- you want a working multi-agent prototype in Python quickly

## Pick Microsoft Agent Framework when

- your team works in .NET or builds on Azure and Microsoft Foundry
- you are moving an existing Semantic Kernel or AutoGen project, since the docs include migration guides

Sources: [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts), [LangGraph checkpointers (JavaScript)](https://docs.langchain.com/oss/javascript/langgraph/checkpointers), [CrewAI docs](https://docs.crewai.com/), [CrewAI installation](https://docs.crewai.com/en/installation), [Microsoft Agent Framework overview](https://learn.microsoft.com/en-us/agent-framework/overview/)

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C13 pgvector vs Qdrant vs Pinecone](./13-pgvector-vs-qdrant-vs-pinecone.md) | Next: [C15 LlamaIndex vs LangChain](./15-llamaindex-vs-langchain.md)

Related: [C4 Workflow vs agent](./04-workflow-vs-agent.md), [6.9 Human approval steps](../concepts/06-agents-and-tools/06-09-human-approval-steps.md), [C15 LlamaIndex vs LangChain](./15-llamaindex-vs-langchain.md)

Go deeper: [LangGraph vs CrewAI vs Microsoft Agent Framework](https://www.masterdexter.io/learn/compare/langgraph-vs-crewai-vs-microsoft-agent-framework)
