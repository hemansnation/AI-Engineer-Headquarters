# U21 How prompt injection hides in a web page or email

How text inside content your agent reads can become instructions it follows.

[DIAGRAM: an attacker's email with hidden text, an email agent reading it into the context next to the system prompt, and the model treating the hidden text as an instruction and calling a send-email tool with private data.]

You are following an indirect prompt injection, where the attacker never talks to your app and instead puts instructions in content your agent will read.

## Step by step

1. an attacker writes instructions into a web page, an email, a document or a tool result, sometimes hidden as white text, tiny fonts or HTML comments
2. a user asks for something ordinary, like a summary of today's email, and the agent places that content in the context
3. the model sees all of it as tokens and has no reliable way to tell your instructions from text inside the data
4. the model follows the injected text, for example by searching the inbox for a password reset link
5. it uses a tool that sends data out, like sending an email, calling a URL or showing an image whose link carries the data

## Why it matters

The attack needs 3 things together: the agent reads untrusted content, it can reach private data, and it has a way to send data out.

No filter or prompt catches every injection, so you reduce the risk by removing one of the 3, for example by asking the user before any send action, limiting tools while untrusted content is in the context, and blocking links to unknown domains.

## What breaks in production

- a hidden instruction in a support ticket that makes the agent change a refund amount
- a markdown image whose URL carries conversation data to an attacker's server when the chat displays it
- relying on a line in the system prompt that tells the model to ignore instructions in documents

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U20 How an LLM judge grades an answer](./20-how-an-llm-judge-grades-an-answer.md) | Next: [U22 How semantic caching matches similar questions](./22-how-semantic-caching-matches-similar-questions.md)

Related: [8.5 Prompt injection: direct and indirect](../concepts/08-guardrails-and-security/08-05-prompt-injection-direct-and-indirect.md), [8.7 Agent permissions and sandboxing](../concepts/08-guardrails-and-security/08-07-agent-permissions-and-sandboxing.md), [U13 How AI web search with citations works](./13-how-ai-web-search-with-citations-works.md)

Go deeper: [Prompt injection](https://www.masterdexter.io/learn/security-and-governance/prompt-injection)
