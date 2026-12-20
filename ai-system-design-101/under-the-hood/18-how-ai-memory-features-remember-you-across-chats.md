# U18 How AI memory features remember you across chats

The general way assistants save facts about you and bring them back in a new chat.

[DIAGRAM: a chat where an extraction step pulls out a fact and writes it to a per-user memory store, and a later new chat retrieving the relevant memories and adding them to the prompt.]

You are following the general pattern behind memory features in chat assistants.

Each product's internals differ and aren't fully published, and some products also search your past chats directly, so read this as the common shape, not any one product's design.

## Step by step

1. during or after a chat, a model call picks out what is worth keeping, like your role, preferences or ongoing projects, or you ask it to remember something
2. the fact is written to a memory store tied to your account, often as short text and sometimes with an embedding
3. new facts are compared with saved ones, so an update replaces an old fact instead of adding a contradiction
4. when you start a new chat, the system loads memories, either a short list in full or only the ones relevant to your message
5. those memories go into the prompt, usually near the system prompt
6. the model uses them in its answer, and you can usually view or delete what was saved

## Why it matters

The model has no storage of its own between chats, it only remembers what the system puts back into the prompt, so memory is a context engineering problem.

So what gets saved, how it is retrieved and how users correct it decide whether memory helps or hurts.

## What breaks in production

- a one-off remark saved as a lasting preference and applied to every later chat
- an old fact, like a previous job or a finished project, kept forever because nothing updates it
- sensitive information saved when the user didn't expect it to be

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U17 How a voice agent handles interruptions and turn-taking](./17-how-a-voice-agent-handles-interruptions-and-turn-taking.md) | Next: [U19 How text-to-SQL turns a question into a query](./19-how-text-to-sql-turns-a-question-into-a-query.md)

Related: [4.4 Short-term and long-term memory](../concepts/04-context-and-memory/04-04-short-term-and-long-term-memory.md), [4.5 Per-user memory and privacy](../concepts/04-context-and-memory/04-05-per-user-memory-and-privacy.md), [13.8 Design long-term memory for an assistant](../concepts/13-interview-corner/13-08-design-long-term-memory-for-an-assistant.md)

Go deeper: [Agent memory](https://www.masterdexter.io/learn/agents-and-tool-use/agent-memory)
