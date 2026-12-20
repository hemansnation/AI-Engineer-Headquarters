# 4.6 Context budget: what to cut first

How to split a fixed context window between its parts, and what to remove when the request gets too big.

[DIAGRAM: a context window drawn as one bar divided into system prompt, tools, retrieved chunks, chat history, new message and room for the answer, with numbered arrows showing the order in which parts get cut.]

The context window is a fixed budget, and the system prompt, tool definitions, retrieved documents, chat history, the new message and the answer all share it.

On most models the output tokens count against that window too, so if you fill it with input, the answer gets cut short or the request fails.

So decide ahead of time roughly how many tokens each part may use, count them with the model's tokenizer before you send the request, and cut when a part goes over.

Cut first what is cheapest to lose: older chat turns can become a summary, tool results the model already used can become a one-line note, retrieved chunks beyond the best few can go, and tool definitions the current step can't use can stay out.

Keep the system instructions, the user's current message and the facts the answer depends on, because cutting those changes what the model is answering.

Trim history from its oldest turns after the system prompt, because code that simply drops text from the start of the request removes the system prompt first.

## What breaks in production

- long conversations that fail with a context length error because no room was kept for the answer
- truncation code that removes the system prompt, so the assistant forgets its rules in long chats
- a retrieved chunk cut to save tokens that was the one holding the answer

## Try it

Take your longest real conversation, count the tokens of each part of the request, and write down which part you would cut first if it doubled.

---

Part 1: Concepts > Context and memory | Last checked: December 2026

Previous: [4.5 Per-user memory and privacy](./04-05-per-user-memory-and-privacy.md) | Next: [5.1 What is RAG?](../05-retrieval-and-rag/05-01-what-is-rag.md)

Related: [2.3 Context window: what the model can see](../02-llm-calls/02-03-context-window-what-the-model-can-see.md), [4.1 Context engineering: what goes into each call](./04-01-context-engineering-what-goes-into-each-call.md), [4.3 Summarizing long conversations](./04-03-summarizing-long-conversations.md)

Go deeper: [Context windows](https://www.masterdexter.io/learn/llm-fundamentals/context-windows)
