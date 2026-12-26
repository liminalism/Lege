# Agent protocol

## Verification

For page changes, check the output plan first, then reopen the exported file.
In Preserve mode, compare passed-through JBIG2 mask bytes separately from
decoded background colour. Check OCR text when enabled and exercise each
affected PDF or DjVu writer.

## Project knowledge (AKR)

Durable project knowledge lives in `.akr/` as typed records, not in Markdown.
`docs/generated/` is build output. Follow this protocol.

`knowledge.*` below are MCP tool names; the CLI spells them without the prefix:
`knowledge.context` → `akr context`, `knowledge.get` → `akr get`,
`knowledge.search` → `akr search`, `knowledge.propose` → `akr propose`,
`knowledge.revise` → `akr revise`, `knowledge.supersede` → `akr supersede`,
`knowledge.evidence_add` → `akr evidence add`, `knowledge.complete` →
`akr complete`, `knowledge.papercut` → `akr papercut -m <agent>`,
`knowledge.validate` → `akr check`. There is no `akr knowledge ...` subcommand.

**Before starting any task**
1. `knowledge.context --goal <milestone|work|track>` for the thing you are working on.
   Add `--paths` for the files you expect to touch.
2. Read the bundle in full. Contradictions and staleness warnings are always included
   and are never noise.

**While working**
- Look things up with `knowledge.get`; find them with `knowledge.search`.
  Search ranks results; it never grants authority. A record's standing comes from its
  state, its scope, and its relations.
- Scratch notes go in `.agent/scratch/`. Nobody reviews them and nothing depends on them.

**When something becomes durable**
- New knowledge: `knowledge.propose`. Observations need `observed_at` and, if they can
  go out of date, `watches`.
- Changed knowledge: `knowledge.revise`. Never edit a `.akr` file directly, and never
  edit a record that is not `proposed`.
- Replacing a plan: `knowledge.supersede`, with a disposition for every unfinished
  child. The tool will list them; answer each one.
- Finishing work: record what you observed with `knowledge.evidence_add`, then
  `knowledge.complete` with evidence for every acceptance check. Evidence records
  state what was observed; they never state what they verify.
- Unsure what a kind requires? `akr explain <kind>` prints its schema.

**Papercuts**
- When you hit a small friction while working — a tool call that missed and had to be
  retried, a confusing or undocumented setup step, a flaky command, a stale cache, a
  misleading error, a non-obvious gotcha — log it with `knowledge.papercut` (or
  `akr papercut -m <agent> "message"`). One or two sentences: what you were doing,
  what got in the way (a guess at the cause/fix is a bonus). Do this proactively, in
  the moment, even though none of these are blocking — logged together they show where
  the project needs sanding down. This is distinct from durable records (knowledge) and
  from `.agent/scratch/` (working notes).

**Never**
- Never edit `docs/generated/` — it is regenerated and CI checks it.
- Never read `.akr/cache/` — it is a private cache.
- Never delete a record. Move it to a terminal state instead.

**Before handing back**
- `knowledge.validate`. If it reports diagnostics, fix them or say so explicitly.
