# 6.14 Voice agents

What changes when an agent listens and talks instead of reading and writing text.

[DIAGRAM: 2 designs side by side, a cascade of speech-to-text, LLM and text-to-speech with streaming between each stage, and a single speech-to-speech model, both with a turn detector that handles pauses and interruptions.]

A voice agent has 2 problems a chat agent doesn't have, it has to answer fast enough to feel like a conversation, and it has to know when the person has finished speaking.

A common design is a cascade, where speech-to-text turns the audio into text, an LLM decides the reply and calls tools, and text-to-speech turns the reply back into audio.

Each stage adds delay, so every stage streams, and the agent starts speaking as soon as the first sentence of the reply is ready.

The other design is a speech-to-speech model that takes audio in and returns audio out, which can respond with less delay, but gives you less control over each stage and less text to log and check.

Turn detection decides when the user has stopped talking, because a pause isn't always the end of a turn, and when the user interrupts, the agent has to stop speaking and drop the rest of its reply.

A slow tool call means silence on the line, so the agent should say something like let me check that before it waits.

## What breaks in production

- the agent cuts in while the caller is still reading out a long number
- the agent keeps talking after the user interrupts
- a misheard name or number from speech-to-text passed straight into a booking tool

## Try it

Record 10 test calls, measure the time from the end of the user's speech to the first audio of the reply, and find which stage takes the most of it.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.13 Browser and computer-use agents](./06-13-browser-and-computer-use-agents.md) | Next: [7.1 Why benchmark scores don't tell you if your app works](../07-evals/07-01-why-benchmark-scores-don-t-tell-you-if-your-app-works.md)

Related: [U17 How a voice agent handles interruptions and turn-taking](../../under-the-hood/17-how-a-voice-agent-handles-interruptions-and-turn-taking.md), [9.2 Latency: where the time goes](../09-production/09-02-latency-where-the-time-goes.md), [2.6 Streaming responses](../02-llm-calls/02-06-streaming-responses.md)

Go deeper: [Voice agents](https://www.masterdexter.io/learn/agents-and-tool-use/voice-agents)
