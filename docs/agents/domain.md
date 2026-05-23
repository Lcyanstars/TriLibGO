# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

## Layout

This is a single-context repo.

Expected domain-doc locations:

- `CONTEXT.md` at the repo root
- `docs/adr/` for architectural decision records

These files may not exist yet. The current project documentation is scattered across files such as `docs/design.md`, `docs/board-rules.md`, plans, reviews, and README-style documents. Skills should read the available docs relevant to the task, then let `CONTEXT.md` and ADRs grow incrementally when decisions or terms are clarified.

## Before exploring, read these

- `CONTEXT.md`, if it exists
- Relevant ADRs under `docs/adr/`, if they exist
- Relevant existing project docs, especially `docs/design.md`, `docs/board-rules.md`, `README.md`, and nearby plan or review files when they apply to the task

If these files do not exist or do not cover the area being changed, proceed with source-backed exploration instead of blocking.

## Use project vocabulary

When output names a domain concept, use the term as defined in `CONTEXT.md` or the closest existing project documentation. Do not introduce new terminology casually.

If the concept is important but not documented, note the gap and suggest capturing it in `CONTEXT.md` or an ADR.

## Flag ADR conflicts

If output contradicts an existing ADR, surface the conflict explicitly instead of silently overriding the decision.
