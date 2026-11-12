# Compliance notes

**This is not legal advice.** These notes describe the choices made for a portfolio project with no real users and a fictional operator. They are an engineering analysis, not a legal opinion. Choices that were open are recorded in `docs/adr/0004-compliance-choices.md`.

## 1. AI Act risk level

**Classification: limited risk (transparency obligations).**

Reasoning:

- The assistant answers customer-support questions (invoices, plan, consumption, FAQ) and can open a support ticket after explicit customer confirmation.
- It is not a prohibited practice (no manipulation, social scoring or biometric use).
- It is not in an Annex III high-risk area: it does not decide on access to essential services, credit, employment, education or law enforcement. It never grants, cancels or changes a contract; it only reads the customer's own data and creates tickets.
- A chatbot that talks to people falls under the transparency rule: the user must know they are talking to an AI system (section 5).

This classification would change if the assistant started to take decisions with a legal or similarly significant effect on a customer (for example refusing a service or setting a price). It would then need a new analysis.

## 2. Personal data processed and why

| Data | Where | Why |
|---|---|---|
| Customer id (from the authenticated session) | all requests, audit log | scope every query to the one customer |
| Name, email, phone, address | customer tables | answer account questions |
| Invoices, plan, consumption, tickets | customer tables | answer billing, usage and ticket questions |
| Free text typed by the customer | chat, traces | needed to answer |
| Action requests and results | `action_requests`, `audit_log` | prove who approved what, and prevent double execution |
| FAQ documents | pgvector | contain no personal data |

Data minimisation rules enforced in code:

- The customer id always comes from the session, never from model output or user text.
- Generated SQL is validated and isolated to the session's customer before running (`sql_engine.validate`, `sql_engine.isolate`).
- `check_output` blocks answers that contain another customer's id, name or email.
- Retrieved text and tool results are wrapped as data (`agent/guardrails/delimiters.py`).
- The project uses synthetic data only. Real customer data must never be sent to the free-tier LLM providers used here.

## 3. Retention

Chosen periods (reasons in ADR 0004):

| Data | Retention |
|---|---|
| Langfuse traces (already masked) | 30 days |
| Chat history in Redis / session state | 24 hours after last activity |
| `audit_log` and `action_requests` | 12 months |
| Customer tables | as long as the customer relationship lasts (source system, out of scope) |

Status: these periods are decisions, not yet all enforced by code. A purge job for traces and audit rows is not implemented and is listed as an open item.

## 4. PII masking

- `agent/guardrails/pii.py` (`mask_pii`) replaces emails, French and international phone numbers and IBANs with `[EMAIL]`, `[PHONE]`, `[IBAN]`.
- It is applied through a logging filter (`install_log_masking`) and a Langfuse masking function (`langfuse_mask`), so logs and traces are masked before storage.
- Masking uses regexes: it does not detect names or free-form addresses. This is a known limit.
- Verification of exported traces (`scripts/scan_traces.py`, `results/pii_scan.json`) belongs to the measurement step of Phase 4. No figure is claimed here.

## 5. AI disclosure and reaching a human

- The UI and the first message of every conversation must state that the customer is talking to an AI assistant and that answers can be wrong.
- The customer must always be able to ask for a human advisor. The assistant answers such a request with the support contact and offers to open a ticket (a write action, subject to confirmation and to the limit of 3 write actions per session per hour).
- Write actions are never run without the customer's explicit approval, and each one is recorded in `audit_log`.
- Status: the disclosure text and the "talk to a human" path are requirements for `ui/` and `agent/`, which are outside the ownership of this task.

## 6. Limits of this document

- No data protection impact assessment, legal basis review or processor contracts were done: the operator is fictional.
- The real providers (Mistral, Groq, Gemini) are third-party processors. A production deployment would need agreements and a check of where data is processed.
