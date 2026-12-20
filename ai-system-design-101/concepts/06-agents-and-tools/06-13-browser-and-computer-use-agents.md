# 6.13 Browser and computer-use agents

How an agent uses a website or a desktop app the way a person does, and when you shouldn't let it.

[DIAGRAM: a loop where the agent takes a screenshot, the model reads it and returns an action like a click at a position or typed text, the harness runs that action in a sandboxed browser or virtual machine, and a new screenshot goes back to the model.]

Some systems have no API, only a screen, like an old internal tool or a website form that people fill in by hand.

A computer-use agent works in a loop, it takes a screenshot, the model decides an action like a click at a position, typing text or scrolling, your code runs that action, and a new screenshot goes back to the model.

A browser agent can also read the page's structure, like the accessibility tree, which gives it element names and text instead of only pixels.

Each step needs a model call with an image or a page, so these agents are slower and more expensive than an API call that does the same thing.

Everything on the screen goes into the context, so a web page or an email can carry text that tries to give the agent new instructions.

So if an API exists, use the API, and run browser agents in a sandboxed browser or virtual machine, with no logins they don't need and a person approving anything that submits, pays or sends.

## What breaks in production

- a page layout changes and the agent clicks the wrong button
- a hidden instruction on a web page that the agent follows
- an agent logged in to a real account that completes a purchase nobody approved

## Try it

For one task you planned to give a browser agent, check first whether the site has an API or an export that gives you the same result.

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.12 Background agents that run without you watching](./06-12-background-agents-that-run-without-you-watching.md) | Next: [6.14 Voice agents](./06-14-voice-agents.md)

Related: [U16 How a computer-use agent sees the screen and clicks](../../under-the-hood/16-how-a-computer-use-agent-sees-the-screen-and-clicks.md), [8.5 Prompt injection: direct and indirect](../08-guardrails-and-security/08-05-prompt-injection-direct-and-indirect.md), [8.7 Agent permissions and sandboxing](../08-guardrails-and-security/08-07-agent-permissions-and-sandboxing.md)

Go deeper: [Computer-use agents](https://www.masterdexter.io/learn/agents-and-tool-use/computer-use-agents)
