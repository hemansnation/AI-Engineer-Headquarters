# 1.5 How to read the diagrams in this guide

What the boxes, arrows, numbers and colours mean in the diagrams on these pages.

[DIAGRAM: a small legend showing a component box, a labelled arrow for data flow, numbered circles for the order of steps, and the colour key.]

Most pages in this guide start with one diagram of the system the page explains, and every diagram follows the same few conventions so you can read it in a few seconds.

A box is a component, like your app, the model, a vector database or a tool, and its label says what it does in your system.

An arrow shows data moving from one component to another, and the label on the arrow says what moves, for example a prompt, retrieved chunks or a tool result.

Numbered steps show the order things happen in one request, so follow the numbers instead of reading left to right when the flow loops back, as it does when an agent calls a tool and returns to the model.

Colours group components by their role, so you can see at a glance which parts are the model, which parts are your code and which parts hold data.

[ADD: final colour key once the MasterDexter diagram style is applied]

A diagram shows the main path of one request, not every edge case, so the text on each page covers what happens when a step fails.

## What breaks in production

- a diagram copied into a design doc without the failure paths, so nobody plans for a timeout or an empty search result
- arrows read as direct calls when your own system needs a queue between the parts for long tasks

## Try it

Draw the request path of your own app with boxes, labelled arrows and numbered steps, and see which step you can't label yet.

---

Part 1: Concepts > Start here | Last checked: December 2026

Previous: [1.4 What changed in AI systems in 2026](./01-04-what-changed-in-ai-systems-in-2026.md) | Next: [2.1 What happens when you call an LLM API](../02-llm-calls/02-01-what-happens-when-you-call-an-llm-api.md)

Related: [1.3 Anatomy of an AI app: from user request to answer](./01-03-anatomy-of-an-ai-app-from-user-request-to-answer.md), [12.1 AI system design patterns map](../12-design-patterns/12-01-ai-system-design-patterns-map.md), [U2 How a chat assistant answers your message, from send to streamed reply](../../under-the-hood/02-how-a-chat-assistant-answers-your-message-from-send-to-streamed-reply.md)

Go deeper: [AI system design](https://www.masterdexter.io/learn/ai-system-design)
