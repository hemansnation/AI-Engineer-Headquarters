# 12.2 Exact values pattern

How to keep numbers, prices and IDs correct when a model writes the answer.

[DIAGRAM: a question going to a read-only query tool that returns exact values, the values passed to the model as structured data, and a check after generation that compares every number and ID in the answer with the source.]

A model writes numbers as tokens, so even with the right value in its context it can round it, swap 2 digits or calculate a total wrong.

For example, the database says an order total is 1,284.50, the answer says 1,248.50, and nothing in the system crashes.

Retrieval doesn't fix this, because the data was found correctly and the error happens during generation.

So the rule is that exact values come from code, and the model only writes the language around them.

1. detect that the question needs exact data, through a router or the agent's choice of tool
2. fetch the values with a validated, read-only query
3. pass them to the model as structured data and ask it to use them as given
4. after generation, extract every number and ID from the answer, compare it with the source, and block or repair a mismatch
5. for tables and dashboards, render the values straight from the data and let the model write only the commentary

For the most critical answers, put the values into a template with code and use the model only for the sentences around them.

## What breaks in production

- a check that treats 44000, 44k and 44,000.00 as different values, so it flags correct answers or misses wrong ones
- no decision on what happens after a mismatch, whether to regenerate, fall back to a template or show the table without commentary
- mismatch rate never tracked per route, so you don't know how often the model changes numbers

## Try it

Pick 20 answers from your logs that contain numbers, compare each number with your database, and count how many differ.

---

Part 1: Concepts > Design patterns | Last checked: December 2026

Previous: [12.1 AI system design patterns map](./12-01-ai-system-design-patterns-map.md) | Next: [12.3 Hybrid fleet](./12-03-hybrid-fleet.md)

Related: [3.6 Validating model output](../03-prompts-and-structured-output/03-06-validating-model-output.md), [U19 How text-to-SQL turns a question into a query](../../under-the-hood/19-how-text-to-sql-turns-a-question-into-a-query.md), [13.7 Design text-to-SQL for business users](../13-interview-corner/13-07-design-text-to-sql-for-business-users.md)

Go deeper: [Exact values pattern](https://www.masterdexter.io/learn/ai-system-design/patterns/exact-values-pattern)
