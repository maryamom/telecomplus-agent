# ADR 0004: Compliance choices

Status: accepted. This is not legal advice.

## Context

`docs/compliance.md` needs concrete choices for risk level, retention and disclosure. The project has no real users and uses synthetic data, so the choices are reasonable defaults, not a legal review. This ADR rests on design reasoning, not on a measurement: no file in `results/` supports it, and none is claimed.

## Decisions

1. **Risk level: limited risk.** The assistant informs and creates tickets after confirmation; it takes no decision with legal or similar effect. Only the transparency obligation applies. Revisit if that changes.
2. **Trace retention: 30 days.** Long enough to debug and to run evaluations and the PII scan; short because traces hold free text. Traces are already masked by `mask_pii`.
3. **Chat/session retention: 24 hours after last activity.** A support conversation needs context for a day at most.
4. **Audit log retention: 12 months.** It is the proof of who approved which write action; it holds customer id and arguments, no free chat text. A year covers a normal billing dispute window.
5. **Masking by regex, not by a model.** Predictable, no extra dependency, no data sent out. Cost: names and addresses are not masked.
6. **Disclosure and human contact.** AI disclosure at conversation start; a human can always be requested.

## Consequences

- Purge jobs for traces and audit rows must be written; they are not part of this task.
- UI disclosure text and the human-handoff path need changes in `ui/` and `agent/`, owned by other tasks.
- Names in free text can reach traces; this stays a documented limit.
