# 12.6 Router plus specialists

How one router sends each request to a specialist prompt, model or agent built for that kind of request.

[DIAGRAM: a router classifying incoming requests and sending each one to a specialist, for example billing, code or long documents, each with its own prompt, tools and model, plus a fallback route for requests that fit none.]

One prompt that handles every kind of request keeps growing, and every change you make for one case can break another.

Router plus specialists splits that work, so a router decides what kind of request it is and a specialist built for that kind handles it.

A specialist can be a prompt, a model or an agent with its own instructions and tools, for example one for billing questions with order tools, one for code with a code model, and one for long documents.

The router can be rules on keywords or endpoints, a classifier, a semantic router that compares the request with example requests for each route, or a small LLM.

Start with rules when your categories are clear, because rules are fast, cheap and easy to debug.

Give the router a fallback route for requests that fit no specialist, and evaluate it on labeled real requests, because a misrouted request gets a confident answer to the wrong question.

Each specialist then stays small enough to test on its own eval set and change without touching the others.

## What breaks in production

- misrouting hidden inside an overall quality number, because quality was never tracked per route
- shared rules like tone and policy copied into every specialist prompt, so they drift apart over time
- 5 specialists built for traffic that one prompt handled well

## Try it

Label 100 real requests with the specialist each one should go to, run your router on them, and count where it disagrees.

---

Part 1: Concepts > Design patterns | Last checked: December 2026

Previous: [12.5 Retrieve, generate, verify](./12-05-retrieve-generate-verify.md) | Next: [12.7 Cheatsheet: which pattern for which problem](./12-07-cheatsheet-which-pattern-for-which-problem.md)

Related: [9.5 Model routing](../09-production/09-05-model-routing.md), [6.7 Multi-agent systems: planner, workers and reviewer](../06-agents-and-tools/06-07-multi-agent-systems-planner-workers-and-reviewer.md), [12.3 Hybrid fleet](./12-03-hybrid-fleet.md)

Go deeper: [Model routing and gateways](https://www.masterdexter.io/learn/llmops/model-routing-and-gateways)
