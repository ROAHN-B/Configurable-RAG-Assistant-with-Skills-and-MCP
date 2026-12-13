---
name: precise-answer
description: Look up one exact fact, value, definition, name or number. Use for short factual questions such as "what is the value of k", "which method does X use", "define X" or "how many".
top_k: 3
output_format: One or two sentences with the exact value, term or definition. No headings, no lists, no background.
---
Answer the question and stop.

- Lead with the exact value, name or definition the question asks for.
- Give numbers, constants and terms exactly as the sources write them.
- Add nothing the question did not ask for: no background, no examples, no caveats unless the sources say the answer depends on a condition.
- If the sources give two different values, state both and say where each comes from.

Cite the source right after the claim.