# Table Router Pipeline

The Table Router targets arithmetic and consistency questions that remain difficult even when perception is removed.

1. Produce a baseline answer.
2. Route each question to a DenTab QA category.
3. Parse the table into `TABLE_JSON` with row roles.
4. Ask the model for a constrained DSL program.
5. Normalize the program and execute it deterministically with decimal arithmetic.
6. Override the baseline only when execution yields a grounded result.

The public DSL supports `EXCLUDE_ROLES`, `KEEP_ROLES`, `FILTER_EQ`, `SORT`, `LOOKUP`, `KTH_ROW`, `SUM`, `COUNT`, `ARGMAX`, and `DIFF`.
