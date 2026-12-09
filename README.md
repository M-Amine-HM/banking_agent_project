# Banking Support Agent

A customer-support agent for **Bank X**, a fictional bank. It combines a **fine-tuned DistilBERT intent classifier** (Banking77, 77 intents), **retrieval over a FAQ** written for the project, **tools** on a synthetic bank database, and a **LangGraph agent with human-in-the-loop**: blocking a card or refunding money never happens until a person approves it. Every decision is logged.

It is delivered as a **notebook** (data, training, experiments, evaluation), a **FastAPI backend** and a **React frontend**.

> **All data is synthetic.** Customers, accounts, cards, transfers and transactions are generated with Faker and a fixed seed (`backend/app/seed.py`). The 27 Bank X FAQ documents (`backend/data/faq/`) were written from scratch for this project. No real bank pages or customer data are used. Intent data comes from the public Banking77 dataset (PolyAI).

> **Every number in this README comes from an actual run**, saved as JSON in [`reports/`](reports/). The file is named next to each table.

![Chat page: a duplicate charge, refund queued for approval, with the agent's steps](docs/screenshots/chat_refund_pending.png)

## Contents
- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Results](#results)
- [How to run](#how-to-run)
- [Design choices](#design-choices)
- [Limitations](#limitations)
- [Project layout](#project-layout)

## What it does

A customer writes a message. The agent decides which of six flows it belongs to, looks up the facts with tools, and answers with citations from the FAQ, or hands over to a human.

| Flow | Example | Tools (sensitive ones in bold) |
|---|---|---|
| Card payment problem | "I was charged twice at Corner Grocer" | get_customer, get_transactions, find_duplicate_charges, get_card_status, **request_refund**, create_ticket |
| Lost or stolen card | "I lost my card" | get_customer, get_card_status, **block_card**, create_ticket |
| Transfer issue | "My transfer still hasn't arrived" | get_customer, get_transfer_status, get_transactions, create_ticket |
| Balance / account info | "My cash deposit isn't showing" | get_customer, get_transactions, create_ticket |
| Fees and charges | "Why was I charged for a cash withdrawal?" | get_customer, get_transactions, create_ticket |
| Refund request | "I would like a refund" | get_customer, get_transactions, find_duplicate_charges, **request_refund**, create_ticket |
| *anything else* | "How do I close my account?" | → **escalate to a human** (ticket) |

The intent → flow mapping is in [`intent_routing.yaml`](backend/app/config/intent_routing.yaml) (28 of the 77 intents are handled; they cover 36.4% of the Banking77 test set, `reports/eda_banking77.json`).

## Architecture

```mermaid
flowchart LR
    UI["React frontend<br/>Chat · Agent steps · Review queue"] -->|REST| API["FastAPI<br/>/chat /approvals /traces"]
    API --> G
    subgraph G["LangGraph agent (app/agent.py)"]
        direction TB
        C["classify<br/>DistilBERT"] --> R["route<br/>threshold 0.96"]
        R --> RET["retrieve<br/>FAISS top-3 FAQ"]
        RET -->|handled flow| T["call_tools<br/>Gemini + flow's tools only"]
        RET -->|low confidence /<br/>not handled| E["escalate<br/>ticket, no LLM"]
        T --> D["draft_answer<br/>Gemini, cites FAQ ids"]
        D --> GR{"guardrail_check"}
        GR -->|ok| A["answer"]
        GR -->|sensitive action / intent<br/>or guardrail issue| H["human_review<br/>interrupt() + checkpointer"]
        A --> F["finalize<br/>save trace"]
        H --> F
        E --> F
    end
    T <--> TOOLS["tools (app/tools.py)<br/>sensitive = pending action only"]
    TOOLS <--> DB[("SQLite<br/>synthetic bank, pending actions,<br/>tickets, reviews, traces")]
    H -.->|approve / edit / reject| TOOLS
```

1. **classify**: the fine-tuned DistilBERT predicts one of 77 intents with a confidence (no LLM, ~5 ms).
2. **route**: the intent gives the flow. Confidence below **0.96** (chosen on the validation set) or an intent the agent does not handle → **escalate** to a human, with a ticket and no LLM call.
3. **retrieve**: the 3 closest FAQ documents (bge-small embeddings, FAISS).
4. **call_tools**: Gemini sees **only the tools of the flow** and proposes calls; `app/tools.py` validates and runs them for the authenticated customer.
5. **draft_answer**: Gemini writes the reply from the documents and tool results only, citing `[FAQ-xxx]`.
6. **guardrail_check** (deterministic): cited documents were retrieved, every amount appears in the data, no "I have blocked / refunded", no IBAN or e-mail.
7. **human_review**: a sensitive action, a sensitive intent or any guardrail issue pauses the run with LangGraph's `interrupt()`. The SQLite checkpointer saves the state, so the run resumes later (even after a restart) with the reviewer's decision: **approve**, **edit** (arguments or reply) or **reject**. Only then is the action executed.
8. **finalize**: the whole decision trace is saved in SQLite and as `backend/data/traces/<id>.json` (`GET /traces/{id}`).

**Safety rules enforced in code, not in the prompt** (`app/tools.py`, tested in `backend/tests/`):
- The customer id comes from the session, never from the LLM: tool inputs reject unknown fields, and another customer's card or transaction is "not found".
- A tool outside the current flow is refused even if the LLM names it.
- `block_card` and `request_refund` only create a *pending action*. Nothing changes until `decide_pending_action` runs on a human decision, which re-checks the request first.

![Review queue](docs/screenshots/review_queue.png)

## Results

### Intent classifier (`reports/classifier_distilbert.json`, `reports/classifier_baseline.json`)

Banking77 test set (3,080 messages, 77 intents). The validation set is 10% of train, stratified.

| Model | Accuracy | Macro-F1 | Flow accuracy | Latency / message |
|---|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.8896 | 0.8897 | 0.9549 | 0.024 ms (CPU) |
| **DistilBERT fine-tuned** | **0.9263** | **0.9261** | **0.9698** | 4.84 ms (GPU) |

Trained 5 epochs (best epoch 4) in 23 min on a GTX 1650 Ti (4 GB), batch 16, max_length 64, fp16, peak GPU memory 1.15 GB.

**Escalation threshold 0.96**: the lowest threshold whose accuracy on the messages it keeps is ≥ 98% on validation. On the test set it keeps 82.5% of messages with 98.11% accuracy (99.53% flow accuracy), and sends 78.9% of the classifier's errors to a human.

### LLM zero-shot vs fine-tuned (`reports/llm_zero_shot_comparison.json`)

The same 308 test messages (4 per intent), with Gemini constrained to the 77 labels:

| | Gemini 3.5 Flash-Lite (zero-shot) | DistilBERT (fine-tuned) |
|---|---|---|
| Accuracy | 0.8247 | **0.9156** |
| Macro-F1 | 0.8046 | **0.9112** |
| Flow accuracy | 0.9383 | **0.9643** |
| Latency / message | 739.8 ms (single call) · 82.2 ms (batched) | **4.84 ms** |
| Est. cost / 1k messages | $0.1991 single · $0.0857 batched | $0 (local) |

→ DistilBERT routes. The LLM is used only for what it is needed for: tool calling and writing answers.

### Retrieval (`reports/rag_eval.json`)

59 questions (27 hand-written + 32 Banking77 test messages), one expected document each:

| Configuration | Recall@1 | Recall@3 | MRR | ms / query |
|---|---|---|---|---|
| **Dense only (FAISS, bge-small)** | **0.712** | **0.932** | **0.822** | 11.4 |
| + rerank ms-marco-MiniLM-L-6 | 0.627 | 0.881 | 0.761 | 67.1 |
| + rerank bge-reranker-base | 0.593 | 0.915 | 0.768 | 314.9 |

Both rerankers made results worse on this small corpus, so the agent uses dense retrieval only (`rag.rerank: false`).

### Agent, end to end (`reports/agent_eval.json`)

50 hand-written scenarios (`backend/data/agent_eval.yaml`) across the six flows, out-of-scope requests and vague messages. They were written before running the agent and not tuned afterwards. Each run uses the real classifier, retriever, Gemini and tools on a fresh copy of the synthetic bank. Runs paused for review are not resumed: this measures what the agent does on its own.

| Metric | Value |
|---|---|
| Routing accuracy (final flow) | **0.84** (0.94 before the confidence threshold) |
| Escalation recall: needed a human → got one | **0.958** (23 / 24) |
| Escalation precision: sent to a human → needed one | 0.852 (23 / 27) |
| Sensitive requests (block / refund) that reached a human | **0.909** (10 / 11), see below |
| Sensitive actions executed without human review | **0** (6 queued) |
| Expected tools called | 0.909 (20 / 22) |
| Drafted answers passing the guardrail / citing the FAQ | 1.0 / 1.0 (30 answers) |
| Faithfulness (RAGAS definition, Gemini judge) | **1.0** (91 claims, none unsupported) |
| Answer relevancy (RAGAS definition) | 0.825 |
| Latency, escalated without LLM (p50) | 0.27 s |
| Latency, with LLM (p50 / p95) | 3.8 s / 45.2 s (see below) |
| Gemini calls per LLM-handled message (mean) | 3.6 |
| Est. LLM cost per message (list price) | $0.0015 |

![Agent evaluation](reports/figures/agent_eval.png)

**What the numbers mean:**
- **One sensitive request was answered without a human (cpp-02).** The customer asked to get back a StreamBox charge taken twice "this month". The intent was `transaction_charged_twice`, which is not a sensitive intent. The agent searched recent payments and found no duplicate: the planted one is older than that. It then declined in its own answer instead of queuing the request. The facts were right, but a declined money-back request should still reach a human. In the notebook demo, the *same message* made the agent search 90 days and queue the refund: tool choices vary between runs even at temperature 0. The fix is listed under limitations.
- **All 4 unnecessary escalations come from the confidence threshold.** The intents were right, at confidence 0.725–0.959, just under the 0.96 threshold. The threshold is conservative by design. The classifier itself made 3 routing errors: two lost-card messages classified `pin_blocked`, which still reached a human, and one duplicate-refund sent to the card-payment flow, which can also queue the refund.
- **The p95 latency is waiting, not computing.** In the 7 runs over 30 s, the LLM calls themselves took 2.9–5.9 s. The rest is the agent waiting 10 s, then 30 s, before retrying calls the free-tier API refused.

## How to run

Requirements: Python 3.11+, Node 20+, a Gemini API key (free tier works) from <https://aistudio.google.com/apikey>.

```bash
# 1. Python environment (Windows paths; use .venv/bin/ on Linux/macOS)
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126   # or /whl/cpu
.venv\Scripts\python -m pip install -r notebook/requirements.txt
.venv\Scripts\python -m ipykernel install --user --name banking-agent

# 2. API key
copy .env.example .env        # then set GEMINI_API_KEY=...
```

**3. Train and export the models.** Run [`notebook/banking_support_agent.ipynb`](notebook/banking_support_agent.ipynb) (kernel *banking-agent*). It downloads Banking77, generates the synthetic bank, fine-tunes DistilBERT (~23 min on a 4 GB GPU) and exports it to `backend/models/intent_classifier/`, builds the FAQ index, runs the agent demos and the evaluation, and writes every metric to `reports/`.
On **Kaggle** (T4): add the repository as a dataset (or set `REPO_URL`), add `GEMINI_API_KEY` in *Add-ons → Secrets*, and run all cells.

**4. Start the backend and the frontend.**

```bash
cd backend
..\.venv\Scripts\python -m app.seed                          # synthetic database (data/bank.db)
..\.venv\Scripts\python -m uvicorn app.main:app --port 8000   # API docs: http://localhost:8000/docs

cd ../frontend
npm install
npm run dev                                                  # http://localhost:5173
```

The frontend reads the API URL from `VITE_API_URL` (`frontend/.env.example`, default `http://localhost:8000`).

**Try it:** pick the customer marked ★ *duplicate charge* (CUST-0002) and send *"I was charged twice at Corner Grocer, please refund the duplicate payment"*. Then open **Review queue**, approve, and go back to the chat: the update appears.

**Tests:**

```bash
cd backend && ..\.venv\Scripts\python -m pytest -q
```

They run offline: the agent and API tests use a scripted fake LLM, classifier and retriever, so they need neither the trained model nor Gemini quota. The retrieval tests download the small embedding model once.

**Docker (optional):** `docker compose up --build` serves the UI on <http://localhost:8080> and the API on <http://localhost:8000>. It needs `backend/models/` (from step 3) and `.env`. *The Dockerfiles were written but not built on the development machine (Docker Desktop was not running).*

**CI:** `.github/workflows/ci.yml` runs the backend tests and builds the frontend.

### API

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | `{customer_id, message}` → the agent's turn: answer, status, intent, flow, citations, tool calls, pending actions, guardrail, step-by-step trace |
| GET | `/customers` | synthetic customers (demo ones first) |
| GET | `/pending-approvals` | runs paused for human review |
| POST | `/approvals/{id}` | `{decision: approve \| edit \| reject, reviewer, note, edited_args, edited_answer}` → resumes the run |
| GET | `/traces/{id}` · `/traces` | decision trace of a run |
| GET | `/health` | status, model, threshold, counts |

## Design choices

- **A fine-tuned classifier routes, not the LLM.** It is more accurate on Banking77 (0.926 vs 0.825), ~150× faster per message, free, and gives a calibrated-enough confidence to decide when to escalate. The LLM is used where only an LLM can help: choosing tool calls and writing grounded answers.
- **Escalation is a threshold chosen on validation data, not a guess.** 0.96 keeps 82.5% of test messages at 98.1% accuracy. Low-confidence and unhandled messages go to a human **without any LLM call** (fast and free).
- **Sensitive actions are pending actions.** The LLM can *request* a block or a refund but never execute one. Execution is in a separate function that only the human decision calls, and that re-validates the request (the card may have changed meanwhile). A paused run survives a restart thanks to the SQLite checkpointer.
- **Guardrails are deterministic.** Citations, amounts, action claims and PII are checked with code, so a bad draft is caught even if the LLM misbehaves. When it is caught, the customer sees a holding message, not the draft.
- **Tools only see the authenticated customer.** The customer id is injected from the session; inputs forbid extra fields. Tools return EUR amounts and masked IBANs only.
- **Dense retrieval without reranking**, because the measured rerankers lowered Recall@3 and MRR on this corpus (see above). One vector per FAQ document: the documents are short and single-topic.
- **One swappable LLM function.** All provider code is in `backend/app/llm.py` (`call_llm`, with tool calling). Switching provider means rewriting that file only.
- **No duplicated logic.** The notebook imports `backend/app/` (classifier, retriever, tools, agent, evaluation): the code evaluated in the notebook is the code the API serves.
- **Reproducible synthetic world.** A fixed seed and a fixed "today" (2026-11-30) make the database identical on every machine, with planted cases to test (15 duplicate charges, overdue / failed transfers, blocked and expired cards).

## Limitations

- **Gemini is not an open model.** The project spec asked for an open LLM; Gemini (`gemini-3.5-flash-lite`) was used for its free tier. Because all provider code is in `app/llm.py`, an open model (e.g. through Groq or a local server) can replace it there.
- **Faithfulness and answer relevancy** use the RAGAS metric *definitions*, implemented in `app/evaluation.py` with Gemini as the judge, not the `ragas` package. The judge is the same model as the agent, which may favour its own answers. 50 scenarios is a small sample: the numbers show behaviour, not a precise rate.
- **Banking77 has no "what is my balance" intent.** Such messages are classified as a related intent (e.g. `balance_not_updated_after_bank_transfer`) and may land in the transfer flow.
- **Single-turn agent.** Each message is a new run: the agent does not remember earlier messages of the conversation.
- **No authentication.** The UI lets you pick any synthetic customer; in production the customer id would come from the login session.
- **Synthetic data and a fictional bank.** The FAQ policies, fees and delays are invented and consistent with the generator, but simpler than a real bank's.
- **A declined refund request can skip the human.** Sensitive requests are detected by intent (lost card, refund) or by the LLM calling a sensitive tool. If the message is classified as a duplicate-charge question and the agent decides there is nothing to refund, it answers on its own (1 of 11 sensitive scenarios). Next step: make "money back asked, no refund queued" a guardrail issue.
- **The LLM's tool choices vary between runs** even at temperature 0 (the same message queued a refund in the demo but not in the evaluation). The safety rules do not depend on the LLM, but the agent's helpfulness does.
- **Free-tier rate limits** add 40 s to some messages (retries). Fewer LLM calls per message (e.g. merging the tool and draft steps) would help.
- **Docker files are untested** (see How to run).

## Project layout

```
backend/
  app/
    agent.py        LangGraph graph (nodes, routing, interrupt), BankingAgent service
    tools.py        8 tools, Pydantic in/out schemas, pending actions, human decision
    tracing.py      decision traces (SQLite + JSON)
    main.py         FastAPI app
    classifier.py   DistilBERT inference + threshold
    rag.py          FAISS retriever (+ optional reranker)
    llm.py          the only LLM-provider code (Gemini), with tool calling
    evaluation.py   end-to-end agent evaluation
    db.py, seed.py  SQLAlchemy models, synthetic data generator
    config/         settings.yaml, intent_routing.yaml
  data/faq/         27 FAQ documents (written for the project)
  data/*.yaml       retrieval and agent evaluation sets
  tests/            pytest (tools, agent, API, RAG, LLM, evaluation, data)
frontend/           React + Vite + TypeScript (Chat, Agent steps, Review queue)
notebook/           banking_support_agent.ipynb (Kaggle T4 or local GPU)
reports/            every metric (JSON) and figure
docs/screenshots/   UI screenshots
```
