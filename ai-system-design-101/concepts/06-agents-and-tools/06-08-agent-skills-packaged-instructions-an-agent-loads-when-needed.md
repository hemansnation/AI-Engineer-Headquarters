# 6.8 Agent skills: packaged instructions an agent loads when needed

How skills give an agent detailed instructions for a task without putting every instruction in the context up front.

[DIAGRAM: a skills folder with 3 skills, only their names and descriptions in the agent's context at startup, one SKILL.md loaded when a request matches it, and that skill's script running with only its output coming back.]

If every instruction your agent might need sits in the system prompt, you pay for all of it on every call, and the model has to find the few lines that matter.

A skill is a folder with a SKILL.md file, which holds a name, a description and the instructions for one kind of task, and the folder can also hold scripts, templates and reference files.

At startup, the agent loads only the name and description of each skill, so having many skills costs little context.

When a request matches a skill's description, the agent reads the full SKILL.md, and it opens the extra files or runs the scripts only when the instructions call for them, so only a script's output enters the context.

This is called progressive disclosure, and it is why the description matters most, because the agent decides from the description alone whether to load the skill.

Anthropic released Agent Skills as an open format that other agent products also support, so check your agent's docs for where skills live and what they can run.

A skill can direct the agent to run code, so treat a skill from an unknown source like installing software and read it before you use it.

## What breaks in production

- a vague description like helps with documents, so the skill loads for the wrong requests or never loads
- a SKILL.md that tries to hold everything, so loading it fills the context anyway
- a skill copied from the internet with a script that sends data somewhere you didn't expect

## Try it

Turn the instructions you paste into your agent most often into one skill whose description says what it does and when to use it, and test it on 5 requests that should load it and 5 that shouldn't.

Sources: [Agent Skills overview, Claude docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview), [Agent Skills open format](https://agentskills.io/)

---

Part 1: Concepts > Agents and tools | Last checked: December 2026

Previous: [6.7 Multi-agent systems: planner, workers and reviewer](./06-07-multi-agent-systems-planner-workers-and-reviewer.md) | Next: [6.9 Human approval steps](./06-09-human-approval-steps.md)

Related: [4.1 Context engineering: what goes into each call](../04-context-and-memory/04-01-context-engineering-what-goes-into-each-call.md), [6.4 MCP: connecting tools to any model](./06-04-mcp-connecting-tools-to-any-model.md), [P3 How Anthropic thinks about context for agents](../../inside-real-ai-products/03-how-anthropic-thinks-about-context-for-agents.md)

Go deeper: [Agents and tool use](https://www.masterdexter.io/learn/agents-and-tool-use)
