# 13.1 How to answer an AI system design question

A step-by-step frame for a 45 to 60 minute AI system design interview.

[DIAGRAM: the 7 steps of an answer on a timeline, with the first 5 to 8 minutes spent on clarifying and defining success before any box is drawn.]

An AI system design interview asks you to design a system with an LLM in it, out loud, usually in 45 to 60 minutes.

Classic concerns like scale and storage still apply, but the interviewer also wants to hear how you handle answers that vary, wrong answers that sound right, cost per request and latency measured in seconds.

1. clarify: users, scale, latency, budget, privacy, languages, and what the system must never do
2. define success: the business metric and the eval that shows you meet it
3. decide where an LLM is needed, because rules, search or a script may solve parts of the problem
4. sketch the components along the request path: gateway and cache, input guardrails, orchestration, retrieval, the model, output checks and observability
5. walk the data flow for one request, then go deep wherever the interviewer points
6. name the main trade-offs and failure modes, with how you would detect and limit each one
7. estimate cost and latency out loud: requests per day, tokens per request, cost per request and peak load

Spend the first 5 to 8 minutes on steps 1 and 2, because drawing before you know the constraints is the most common mistake.

Interviewers listen for trade-offs and evaluation more than for tool names.

## What breaks in production

- an agent where a fixed workflow would have worked, which adds cost and more places to fail
- no eval plan, or an LLM judge that nobody checked, so no one can tell whether a change made things worse
- the system prompt treated as the security boundary

## Try it

Pick one question from this section, set a 45 minute timer, answer it out loud while you draw, and then compare your answer with the frame on that page.

---

Part 1: Concepts > Interview corner | Last checked: December 2026

Previous: [12.7 Cheatsheet: which pattern for which problem](../12-design-patterns/12-07-cheatsheet-which-pattern-for-which-problem.md) | Next: [13.2 Design RAG over company documents](./13-02-design-rag-over-company-documents.md)

Related: [13.2 Design RAG over company documents](./13-02-design-rag-over-company-documents.md), [12.7 Cheatsheet: which pattern for which problem](../12-design-patterns/12-07-cheatsheet-which-pattern-for-which-problem.md), [1.1 What is AI system design?](../01-start-here/01-01-what-is-ai-system-design.md)

Go deeper: [AI system design interview](https://www.masterdexter.io/learn/career-and-interviews/ai-system-design-interview)
