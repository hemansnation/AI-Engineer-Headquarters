# C30 Chatbot vs copilot vs agent

How much of the work the AI should do on its own, and what that means for your design.

[DIAGRAM: 3 panels: a chat window where the AI answers and the user acts, an editor where the AI suggests a change the user accepts, and an agent calling tools that change real systems with an approval step before risky actions.]

A chatbot answers questions in a conversation, and it can use RAG or tools to find answers, but the user takes any action.

A copilot sits inside a tool the user already works in, like an editor, a CRM or a document, and suggests the next step, a draft or an edit that the user accepts or changes.

An agent takes a goal and carries out several steps on its own, calling tools that change things, like updating a ticket or sending an email, with approval steps where the risk needs them.

Each one moves more decisions from the user to the system, so each needs more permissions, more evals and more guardrails than the one before it.

## How they differ

| | Chatbot | Copilot | Agent |
|---|---|---|---|
| User's role | asks questions | accepts or edits suggestions | sets the goal and approves risky steps |
| Acts on systems | no | only through the user | yes, through tools |
| Cost of a mistake | a wrong answer | a bad suggestion the user can reject | a wrong action in a real system |

## Pick a chatbot when

- users need answers from documents or data, like policies or product questions
- you want the first version with the lowest risk

## Pick a copilot when

- users already do the work in a tool and want to do it faster
- a person should stay accountable for each output

## Pick an agent when

- the task has many steps toward a known goal and the user doesn't need to watch each one
- you can define permissions, approval steps and tests for every action it can take

---

Part 3: Which one to choose | Last checked: December 2026

Previous: [C29 Coding agent in your editor vs background coding agent](./29-coding-agent-in-your-editor-vs-background-coding-agent.md) | Next: [P1 How Anthropic built a multi-agent research system](../inside-real-ai-products/01-how-anthropic-built-a-multi-agent-research-system.md)

Related: [C4 Workflow vs agent](./04-workflow-vs-agent.md), [6.9 Human approval steps](../concepts/06-agents-and-tools/06-09-human-approval-steps.md), [6.1 Agent: an LLM that decides its own next step](../concepts/06-agents-and-tools/06-01-agent-an-llm-that-decides-its-own-next-step.md)

Go deeper: [Copilot reference architecture](https://www.masterdexter.io/learn/ai-system-design/reference/copilot)
