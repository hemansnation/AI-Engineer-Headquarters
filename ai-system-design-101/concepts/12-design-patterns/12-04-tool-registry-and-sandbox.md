# 12.4 Tool registry and sandbox

How to control which tools an agent can call, with what permissions, and where risky tools run.

[DIAGRAM: an agent asking the orchestrator to call a tool, the orchestrator checking the registry for permission level, rate limit and approval rule, the tool running in a throwaway sandbox, and the call written to an audit log.]

An agent with a general code execution tool and production credentials can do things nobody intended, and a prompt injection hidden in a web page or an email can steer it there.

A tool registry is the list of tools an agent may use, and if a tool isn't in it, the agent can't call it.

Each entry holds the tool's name and version, its description and argument schema, a permission level (read, reversible write or irreversible write), an approval rule, a rate limit, an owner and a credential of its own.

The orchestrator shows each agent only the tools it may use and checks every call before it runs, so unregistered tools and calls over the limit are denied, calls that need a person wait for approval, and the rest go through.

Tools that run code, browse or touch files run in a sandbox, a container or micro-VM that is destroyed after the call, with no network unless needed, resource limits and no secrets beyond that tool's credential.

Every call is logged with the agent, the arguments, the result, the approver and the time.

Tools from MCP servers go through the same registry, so an agent can't connect to any server it finds.

## What breaks in production

- one shared admin credential behind every tool
- a read tool that can write because its database user has write access
- denied calls never monitored, so you miss an agent that keeps trying tools it shouldn't use

## Try it

List every tool your agent can call today and write next to each one its permission level and the credential it runs with.

---

Part 1: Concepts > Design patterns | Last checked: December 2026

Previous: [12.3 Hybrid fleet](./12-03-hybrid-fleet.md) | Next: [12.5 Retrieve, generate, verify](./12-05-retrieve-generate-verify.md)

Related: [8.7 Agent permissions and sandboxing](../08-guardrails-and-security/08-07-agent-permissions-and-sandboxing.md), [6.9 Human approval steps](../06-agents-and-tools/06-09-human-approval-steps.md), [6.3 Designing a tool](../06-agents-and-tools/06-03-designing-a-tool.md)

Go deeper: [Tool registry and sandbox](https://www.masterdexter.io/learn/ai-system-design/patterns/tool-registry-and-sandbox)
