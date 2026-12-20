# 13.7 Design text-to-SQL for business users

A short answer frame for letting business users ask questions of a database in plain language.

[DIAGRAM: a question going through a clarifying step, retrieval of tables and metric definitions from a semantic layer, SQL generation, validation, read-only execution under the user's permissions, and an answer built from the result set.]

1. clarify: which databases and how many tables, who asks and what each person may see, how each metric is defined (for example whether sales means booked, invoiced or net of returns), and whether the answer is a chart, a table or a sentence
2. components: a semantic layer with table meanings, column descriptions, metric definitions and example queries, retrieval of the relevant tables, SQL generation, validation, read-only execution, an answer builder, and a clarifying question for ambiguous requests
3. data flow: retrieve the tables, metrics and examples, generate SQL, parse and validate it (approved tables only, no writes, row and time limits), run it read-only as the user, and render numbers from the result set with the date range and the SQL shown
4. trade-offs: defining each metric once gives consistent answers and needs curation up front, numbers from the result set are exact and less free-form, and running as the user protects data and needs per-user access handling
5. evaluate: real questions with verified results, scored on result match instead of SQL text match, with failures broken down by step
6. cost and latency: timeouts, row limits and query cost checks so one question can't slow the warehouse

Resolve relative dates, like the last 6 months, in code and not in the model.

## What breaks in production

- the same question gets 2 different answers because the model picked the metric definition
- a relative date range computed wrong by the model
- a generated query that scans a huge table and slows the warehouse for everyone

## Try it

Collect 20 real questions from business users, write the verified result for each, and score your system on whether its results match.

---

Part 1: Concepts > Interview corner | Last checked: December 2026

Previous: [13.6 Design a customer support agent](./13-06-design-a-customer-support-agent.md) | Next: [13.8 Design long-term memory for an assistant](./13-08-design-long-term-memory-for-an-assistant.md)

Related: [U19 How text-to-SQL turns a question into a query](../../under-the-hood/19-how-text-to-sql-turns-a-question-into-a-query.md), [12.2 Exact values pattern](../12-design-patterns/12-02-exact-values-pattern.md), [P7 How Uber's QueryGPT writes SQL from a question](../../inside-real-ai-products/07-how-uber-s-querygpt-writes-sql-from-a-question.md)

Go deeper: [Design text-to-SQL](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql)
