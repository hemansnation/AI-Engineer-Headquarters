# 9.3 Streaming in the user interface

How to show a model's answer while it is being written, and what your interface has to handle when you do.

[DIAGRAM: the backend receiving token chunks from the model and forwarding them as server-sent events to the browser, which appends text to the message, with a stop button and a final done event.]

Streaming doesn't make the model faster, it makes the wait feel shorter, because the user starts reading after the first tokens instead of after the full answer.

Most providers stream chunks over server-sent events, and your backend forwards them to the browser over the same kind of connection or a WebSocket.

So your interface now shows an answer that is incomplete for several seconds, and that changes a few things.

Markdown, code blocks and tables arrive half-written, so render them in a way that doesn't jump or break on every chunk.

Give the user a stop button, and when they press it, close the request to the provider too, so the model stops generating tokens nobody will read.

If you check the output with a guardrail, decide what happens to text the user has already seen when the check fails at the end.

Show a clear state when the stream ends early, so a cut answer doesn't look like a finished one.

For output that a program reads, like JSON, you often don't need streaming at all, because your code usually needs the complete object before it can use it.

## What breaks in production

- a proxy or load balancer that buffers the response, so the user sees the whole answer at once anyway
- the connection drops halfway and the interface shows half an answer as if it were complete
- an output check removes an answer the user has already read

## Try it

Run your app behind the same proxy you use in production, stream a long answer, and check that the first words appear before the last ones are generated.

---

Part 1: Concepts > Production | Last checked: December 2026

Previous: [9.2 Latency: where the time goes](./09-02-latency-where-the-time-goes.md) | Next: [9.4 Caching LLM responses](./09-04-caching-llm-responses.md)

Related: [2.6 Streaming responses](../02-llm-calls/02-06-streaming-responses.md), [U3 How streaming sends an answer word by word](../../under-the-hood/03-how-streaming-sends-an-answer-word-by-word.md), [9.2 Latency: where the time goes](./09-02-latency-where-the-time-goes.md)

Go deeper: [Latency and streaming](https://www.masterdexter.io/learn/llmops/latency-and-streaming)
