# U16 How a computer-use agent sees the screen and clicks

How an agent operates an app through screenshots, clicks and typing.

[DIAGRAM: a loop of a screenshot going to a vision-capable model, the model returning an action like click at x and y or type text, the harness performing it in a virtual machine or browser, and a new screenshot coming back.]

You are following one step of the loop that computer-use and browser agents run, which repeats until the task is done.

## Step by step

1. the harness takes a screenshot of the screen or the browser, and some browser agents also send the page's accessibility tree
2. the model reads the screenshot with the task and the earlier steps
3. it decides the next action and returns it as a tool call, like click at a coordinate, type text, scroll or press a key
4. the harness performs that action in a virtual machine, container or browser
5. it takes a new screenshot, so the model can see what changed
6. the loop continues until the model says the task is done, needs the user or hits a step limit

## Why it matters

The agent can work with any app that has a screen, even one with no API, but every step is a model call with an image, so it is slower and costs more than an API call for the same action.

If the app has an API or a script can do the job, use that, and keep computer use for the cases with no other way in.

## What breaks in production

- a click landing in the wrong place because the page moved between the screenshot and the action
- a pop-up or cookie banner covering the button the agent is looking for
- text on a web page telling the agent to do something else, which it reads as an instruction

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U15 How a coding agent reads a repo, edits code and runs tests](./15-how-a-coding-agent-reads-a-repo-edits-code-and-runs-tests.md) | Next: [U17 How a voice agent handles interruptions and turn-taking](./17-how-a-voice-agent-handles-interruptions-and-turn-taking.md)

Related: [6.13 Browser and computer-use agents](../concepts/06-agents-and-tools/06-13-browser-and-computer-use-agents.md), [U21 How prompt injection hides in a web page or email](./21-how-prompt-injection-hides-in-a-web-page-or-email.md), [8.7 Agent permissions and sandboxing](../concepts/08-guardrails-and-security/08-07-agent-permissions-and-sandboxing.md)

Go deeper: [Computer-use agents](https://www.masterdexter.io/learn/agents-and-tool-use/computer-use-agents)
