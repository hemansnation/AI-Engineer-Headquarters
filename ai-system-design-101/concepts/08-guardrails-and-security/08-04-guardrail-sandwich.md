# 8.4 Guardrail sandwich

How input checks, the model and output checks fit around each other in one request.

[DIAGRAM: three stacked layers: input guardrails on top, the model call with only the tools and data this user needs in the middle, output guardrails at the bottom, with the result of every layer written to the trace.]

A guardrail sandwich puts checks on both sides of the model call, input guardrails before it and output guardrails after it.

You need both, because each layer catches problems the other can't see.

An input check can stop a harmful or off-topic request before you pay for a model call, but it can't know what the model will say.

An output check can catch a leaked email address or an invalid refund amount, but by then the bad input has already been processed.

The middle matters too, so give the model only the tools and data that this user and this task need, and a request that slips past both checks can't do much damage.

Order the checks by cost, cheap code checks first and model-based checks only where needed, and write the result of every check to the trace so you can see which layer stopped what.

This pattern doesn't make a system safe on its own, but it reduces the risk, so attack it before launch and keep reading what gets through.

## What breaks in production

- input and output checks owned by different teams with rules that contradict each other
- a large model called in every layer, which adds noticeable latency to simple questions
- a middle layer with full database access, so one missed injection becomes a data leak

## Try it

Draw your request path, mark where each of your current checks runs, and find the layer that has no check at all.

---

Part 1: Concepts > Guardrails and security | Last checked: December 2026

Previous: [8.3 Output guardrails](./08-03-output-guardrails.md) | Next: [8.5 Prompt injection: direct and indirect](./08-05-prompt-injection-direct-and-indirect.md)

Related: [8.1 What guardrails are](./08-01-what-guardrails-are.md), [8.7 Agent permissions and sandboxing](./08-07-agent-permissions-and-sandboxing.md), [12.5 Retrieve, generate, verify](../12-design-patterns/12-05-retrieve-generate-verify.md)

Go deeper: [Guardrail sandwich](https://www.masterdexter.io/learn/ai-system-design/patterns/guardrail-sandwich)
