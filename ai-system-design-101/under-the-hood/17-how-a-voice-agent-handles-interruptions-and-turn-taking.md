# U17 How a voice agent handles interruptions and turn-taking

How a voice agent knows when you stopped talking and what it does when you talk over it.

[DIAGRAM: caller audio going through voice activity detection and speech-to-text, an end-of-turn decision, the LLM and text-to-speech streaming audio back, and a barge-in path where new caller speech stops playback and cancels the reply.]

You are following one turn in a voice agent built as speech-to-text, LLM and text-to-speech, where the caller interrupts the agent mid-sentence.

Speech-to-speech models do some steps inside one model, but face the same decisions.

## Step by step

1. voice activity detection (VAD) watches the caller's audio and marks when speech starts and stops
2. streaming speech-to-text turns the speech into text while the caller is still talking
3. an end-of-turn check decides the caller has finished, using the length of the silence and, in many systems, a model that reads the words so far
4. the LLM starts its reply, and text-to-speech streams audio as soon as the first sentence is ready
5. while the agent speaks, VAD keeps listening to the caller
6. when the caller starts talking, the agent stops playback, cancels the work still running and keeps only the part of its reply that was heard

## Why it matters

Turn-taking is a tradeoff, because waiting longer makes the agent feel slow, while answering sooner makes it talk over people who were pausing to think.

If the agent keeps its full reply in the history, the LLM believes the caller heard things they never heard.

## What breaks in production

- background noise or a cough treated as an interruption, cutting the agent off again and again
- the agent answering in the middle of a phone number because the caller paused between digits
- the agent's own voice coming back through the caller's microphone and being treated as the caller speaking

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U16 How a computer-use agent sees the screen and clicks](./16-how-a-computer-use-agent-sees-the-screen-and-clicks.md) | Next: [U18 How AI memory features remember you across chats](./18-how-ai-memory-features-remember-you-across-chats.md)

Related: [6.14 Voice agents](../concepts/06-agents-and-tools/06-14-voice-agents.md), [U3 How streaming sends an answer word by word](./03-how-streaming-sends-an-answer-word-by-word.md), [9.2 Latency: where the time goes](../concepts/09-production/09-02-latency-where-the-time-goes.md)

Go deeper: [Voice agents](https://www.masterdexter.io/learn/agents-and-tool-use/voice-agents)
