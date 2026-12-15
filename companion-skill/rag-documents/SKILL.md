---
name: rag-documents
description: How to use the document assistant's MCP tools (search_documents, ask, list_collections, list_skills) to answer questions from the private document collection. Use whenever a question may be answered by the user's own documents.
---
# Using the document assistant

The server answers only from the user's documents. Treat its output as the source of truth and
never fill gaps from your own knowledge.

## Workflow
1. If you do not know which collection to use, call `list_collections` and pick the one that
   fits. Pass its name in `collection`. Use `"*"` only when the topic could be in any of them.
2. Pick the tool:
   - **`ask`**: the user wants an answer to a question. It returns a finished, cited answer.
     Use it by default. Pass `skill` (names from `list_skills`) only when the user asks for a
     style such as a summary or a precise fact. `"auto"` lets the server choose.
   - **`search_documents`**: you need the source text yourself: to quote it, compare passages,
     answer a question that combines several topics, or check what `ask` returned. Run several
     searches with different wording for a compound question, then write the answer from the
     chunks.
3. Answer the user from what came back.

## Citing
- Every factual claim gets the source label from the result, written as `[file.pdf, p. 3]`.
  Copy the label exactly; do not invent or reformat it.
- Cite only labels that appeared in a tool result. `ask` returns the cited chunks in `citations`.
  If `unverified_citations` is not empty, do not repeat those citations.

## When the answer is missing
- If `ask` returns `refused: true` (answer "Not found in the documents."), tell the user the
  documents do not contain it. Do not answer from memory and do not rephrase and retry more than
  once.
- If `search_documents` returns no results, or none that address the question, say the same.
- If only part of the question is covered, answer that part, cite it, and say what is missing.

## Errors
Error messages say what to change (unknown collection, bad `top_k`, database unavailable). Fix the
argument and retry once. If the database or the language model is unavailable, tell the user
instead of retrying.