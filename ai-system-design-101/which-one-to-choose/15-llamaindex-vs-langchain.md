# C15 LlamaIndex vs LangChain

Which framework fits when most of your work is data and retrieval, and which when it is agents and tools.

[DIAGRAM: LlamaIndex shown as a pipeline from data connectors to indexes to a query engine, and LangChain shown as an agent harness around a model with tools, running on LangGraph.]

LlamaIndex is a framework for building LLM apps and agents over your data, with data connectors, indexes and vector stores, query and chat engines, agents and event-driven workflows, and the same company runs LlamaParse for parsing messy documents.

LangChain is a framework for building agents, with create_agent as a configurable harness around a model and its tools, a standard interface across model providers, and agents that run on LangGraph for persistence and human-in-the-loop steps.

Both can build RAG and agents, so the choice depends on where most of your effort goes: getting data in and retrieving it well, or wiring models, tools and agent behaviour.

Whichever you pick, log the rendered prompt and the retrieved chunks on every call, because a framework's abstractions can hide exactly the part you need to debug.

## How they differ

| | LlamaIndex | LangChain |
|---|---|---|
| Main focus | ingestion, indexing and retrieval | agents, tools and model integrations |
| Agent orchestration | agents and workflows | create_agent, with LangGraph underneath |
| What it can hide | retrieval details | prompts and model calls |

## Pick LlamaIndex when

- your data comes in many document types and retrieval quality is the main problem
- you want ready-made indexes and query engines to start from

## Pick LangChain when

- the main work is an agent with tools, and you may switch between model providers
- you expect to move to LangGraph later for more control over each step

## You can use both

Many teams use LlamaIndex for ingestion and retrieval and expose it as a tool to an agent built with LangChain, LangGraph or plain code.

Sources: [LlamaIndex framework docs](https://developers.llamaindex.ai/python/framework/), [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview)

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C14 LangGraph vs CrewAI vs Microsoft Agent Framework](./14-langgraph-vs-crewai-vs-microsoft-agent-framework.md) | Next: [C16 vLLM vs SGLang vs Ollama](./16-vllm-vs-sglang-vs-ollama.md)

Related: [C14 LangGraph vs CrewAI vs Microsoft Agent Framework](./14-langgraph-vs-crewai-vs-microsoft-agent-framework.md), [5.2 RAG pipeline end to end: ingest and query](../concepts/05-retrieval-and-rag/05-02-rag-pipeline-end-to-end-ingest-and-query.md), [9.10 Observability and tracing](../concepts/09-production/09-10-observability-and-tracing.md)

Go deeper: [LlamaIndex vs LangChain](https://www.masterdexter.io/learn/compare/llamaindex-vs-langchain)
