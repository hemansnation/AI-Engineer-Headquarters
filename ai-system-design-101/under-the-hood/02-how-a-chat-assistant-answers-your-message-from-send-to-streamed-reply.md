# U2 How a chat assistant answers your message, from send to streamed reply

Every step between pressing send in a chat app and seeing the answer appear.

[DIAGRAM: the browser sending a message to the app server, the server loading history and user settings, building the prompt, an optional retrieval or tool step, the LLM API streaming tokens back, and the server forwarding them to the browser while saving the conversation.]

You are following one message through a typical chat assistant built on an LLM API, though every product adds its own steps.

## Step by step

1. the browser sends your message to the app server with your user ID and conversation ID
2. the server checks authentication and rate limits, and may run an input check
3. it loads the history and builds the prompt: system prompt, earlier turns trimmed to fit, and your new message
4. if the app has retrieval, memory or tools, it adds the retrieved text or tool definitions to the request
5. the server calls the LLM API with streaming on, and if the model asks for a tool, it runs the tool and calls the model again
6. tokens stream back, and the server forwards them to the browser as they arrive
7. when the stream ends, the server saves the full reply, the token usage and a trace of the request

## Why it matters

The model only sees what steps 3 and 4 put into the prompt, so if history is cut badly or retrieval returns the wrong text, the model can't fix it.

Most of the delay and most of the bugs sit around the model call, so you need a trace of every step to know where to look.

## What breaks in production

- a long conversation that silently drops its first messages, so the assistant forgets what the user said at the start
- the user closes the tab mid-stream and the reply is never saved, leaving a gap in the history
- a tool call that times out while the user looks at a spinner with no error

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U1 How an LLM picks the next token](./01-how-an-llm-picks-the-next-token.md) | Next: [U3 How streaming sends an answer word by word](./03-how-streaming-sends-an-answer-word-by-word.md)

Related: [1.3 Anatomy of an AI app: from user request to answer](../concepts/01-start-here/01-03-anatomy-of-an-ai-app-from-user-request-to-answer.md), [4.2 Chat history and conversation memory](../concepts/04-context-and-memory/04-02-chat-history-and-conversation-memory.md), [U3 How streaming sends an answer word by word](./03-how-streaming-sends-an-answer-word-by-word.md)

Go deeper: [Chat assistant query path](https://www.masterdexter.io/learn/teardowns/chat-assistant-query-path)
