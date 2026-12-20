# C3 Prompt engineering vs context engineering

Whether to improve the instructions you write or what goes into the model's context on each call.

[DIAGRAM: A single prompt box with instructions being edited on one side, and on the other side a context builder pulling the system prompt, retrieved chunks, tool results, memory and chat history into one call.]

Prompt engineering is writing and testing the instructions and examples you give the model, like the system prompt, the output format and a few examples.

Context engineering is deciding everything that goes into the context window on each call, which includes the prompt but also retrieved documents, tool results, memory and how much chat history you keep.

In a single call with fixed input the prompt is most of the context, but in a RAG system or an agent the prompt is a small part and most of the tokens come from what your code selects at run time.

## How they differ

| | Prompt engineering | Context engineering |
|---|---|---|
| What you change | the instructions and examples | which information is selected, in what order, and what is cut |
| Where it lives | a prompt template | the code that builds each request |
| Typical failure | unclear instructions or wrong format | missing facts, stale memory, too much noise |

## Pick prompt engineering when

- the task is one call on input the user gives directly, like classifying a ticket or rewriting a paragraph
- the content of the output is right but the format or tone is wrong

## Pick context engineering when

- the model has the right instructions but answers without the fact it needed
- an agent runs for many steps and its context fills with old tool results
- answers get worse as conversations get longer

## You can use both

Context engineering includes the prompt, so once your system retrieves data or calls tools you do both: a clear prompt, and code that decides what sits around it.

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C2 RAG vs long context](./02-rag-vs-long-context.md) | Next: [C4 Workflow vs agent](./04-workflow-vs-agent.md)

Related: [4.1 Context engineering: what goes into each call](../concepts/04-context-and-memory/04-01-context-engineering-what-goes-into-each-call.md), [3.1 System prompt and user prompt](../concepts/03-prompts-and-structured-output/03-01-system-prompt-and-user-prompt.md), [P3 How Anthropic thinks about context for agents](../inside-real-ai-products/03-how-anthropic-thinks-about-context-for-agents.md)

Go deeper: [Context engineering](https://www.masterdexter.io/learn/prompt-and-context-engineering/context-engineering)
