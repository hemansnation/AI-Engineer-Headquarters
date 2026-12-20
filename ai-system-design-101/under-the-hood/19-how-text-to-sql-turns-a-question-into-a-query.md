# U19 How text-to-SQL turns a question into a query

How a question in plain English becomes a SQL query that runs on your database.

[DIAGRAM: a question, a schema search picking the relevant tables and columns, the LLM writing SQL, a validator and a read-only run, and a result table with the SQL shown back to the user.]

You are following one business question, like revenue by region last quarter, through a text-to-SQL system.

## Step by step

1. the system finds the tables and columns that may be relevant, often by searching their descriptions
2. it builds a prompt with those schemas, column descriptions, business definitions, the SQL dialect and a few example question and query pairs
3. the LLM writes a SQL query
4. the system checks that the query parses, is read-only, uses only allowed tables and has a row limit
5. it runs the query with a read-only role that can only see what this user is allowed to see
6. if the database returns an error, the error goes back to the LLM for a limited number of retries
7. the user gets the result with the SQL shown, so they can check what was counted

## Why it matters

The hard part is usually meaning, not syntax, because active customer or revenue has a definition in your business that the schema doesn't show.

A query can run without errors and still answer a different question, so you evaluate it by comparing its results with known correct answers, not by checking that it ran.

## What breaks in production

- a join on the wrong key that duplicates rows and inflates the total
- a column called date that holds the order date in one table and the shipping date in another
- a database user with write access, so a generated query can change data

---

Part 2: Under the hood | Last checked: December 2026

Previous: [U18 How AI memory features remember you across chats](./18-how-ai-memory-features-remember-you-across-chats.md) | Next: [U20 How an LLM judge grades an answer](./20-how-an-llm-judge-grades-an-answer.md)

Related: [13.7 Design text-to-SQL for business users](../concepts/13-interview-corner/13-07-design-text-to-sql-for-business-users.md), [P7 How Uber's QueryGPT writes SQL from a question](../inside-real-ai-products/07-how-uber-s-querygpt-writes-sql-from-a-question.md), [P14 How Pinterest built text-to-SQL](../inside-real-ai-products/14-how-pinterest-built-text-to-sql.md)

Go deeper: [Design text-to-SQL](https://www.masterdexter.io/learn/career-and-interviews/questions/design-text-to-sql)
