# Practo Support Agent

A support agent for clinic-related queries, built as part of my Agentic AI & System Design certification (IIT Roorkee).

It answers clinic policy questions from a small knowledge base (RAG), checks appointment status from a sample dataset, remembers the conversation per session, and escalates stale follow-ups to the care team. Answers are reviewed by a second agent before they are shown, and personal details like phone numbers are masked before logging.

Built with CrewAI, AutoGen, LangChain, ChromaDB and FastAPI, with a simple web frontend. It runs fully offline in mock mode, so no API keys are needed to try it.

## How to run

```bash
pip install -r requirements.txt
CREWAI_DISABLE_TELEMETRY=true MOCK_LLM=true uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000

## Design notes and evaluation

# Final Capstone — Practo Domain Support Agent (CrewAI)

**Track:** **Practo (Healthcare)**  
**Execution Mode:** Runs end-to-end under **`MOCK_LLM=true`** with **zero API keys** and **zero outbound network access** (`CREWAI_DISABLE_TELEMETRY=true`, `OTEL_SDK_DISABLED=true`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).

---

## 1. Reproducible Dataset Design Choices (Part 1, Task 1)

Generated deterministically in [`dataset.py`](dataset.py):
- **Random Seed:** `SEED = 42`
- **Record Count:** `NUM_RECORDS = 48` (`APT-1001` to `APT-1048`)
- **Category Weights:**
  - `General Medicine`: `0.28` -> **11** records
  - `Cardiology`: `0.20` -> **7** records
  - `Dermatology`: `0.20` -> **7** records
  - `Pediatrics`: `0.16` -> **10** records
  - `Orthopedics`: `0.16` -> **13** records
- **Status Weights:**
  - `Scheduled`: `0.35` -> **18** records
  - `Completed`: `0.30` -> **13** records
  - `Cancelled`: `0.15` -> **4** records
  - `No-Show`: `0.10` -> **8** records
  - `Rescheduled`: `0.10` -> **5** records
- **Consultation Fee Range (`consultation_fee_inr`):** `INR 400` to `INR 1,500` (sampled in `INR 50` increments per specialty: General Medicine `400–700`, Pediatrics `500–850`, Dermatology `600–1000`, Orthopedics `700–1200`, Cardiology `900–1500`). *Reasoning:* This range reflects realistic urban Indian outpatient consultation pricing tiers across primary and specialist clinics on Practo.
- **`days_since_created`:** Uniform integer in `[0, 30]` (80th percentile = `25` days).
- **`follow_up_required`:** Bernoulli with `p = 0.22`, yielding **9 / 48 (18.75%)** `True` records (inside the required 10%–30% band).

---

## 2. Knowledge Base & Dual-Chunking RAG Calibration (Part 1, Tasks 2–5)

[`src/knowledge_base.py`](src/knowledge_base.py) defines **12 clinic-policy documents** (4 sentences each) covering every required topic: booking, cancellation/rescheduling window, specialty fees, insurance claims, prescription refills, lab turnaround times, telemedicine eligibility, emergency protocol, data privacy, follow-up discount, second opinion, and home visits.

[`src/rag_core.py`](src/rag_core.py) embeds chunks offline using `SentenceTransformer("all-MiniLM-L6-v2")` and indexes two separate ChromaDB cosine collections:
- `practo_fixed_overlap` (220-char windows, 55-char overlap -> **43 chunks**)
- `practo_sentence` (sentence-level chunks with document title header -> **48 chunks**)

### Empirical Threshold Calibration (Task 4)
Measured top-1 cosine similarity clusters across 5 in-scope and 3 deliberately out-of-scope queries:
- **`fixed_overlap`:** in-scope cluster **`[0.5736, 0.7336]`**, out-of-scope cluster **`[0.0648, 0.1369]`**
- **`sentence`:** in-scope cluster **`[0.6134, 0.7639]`**, out-of-scope cluster **`[0.0736, 0.1450]`**
- **Chosen `SIMILARITY_THRESHOLD`:** **`0.38`** (placed cleanly in the wide empirical gap between `0.1450` and `0.5736`). Out-of-scope queries below `0.38` reliably trigger the `"I don't know..."` fallback.

### Chunking Strategy Comparison (`top_k=3`, Task 5)
| Strategy Collection | Q1 (`doc_02`) | Q2 (`doc_03`) | Q3 (`doc_06`) | Q4 (`doc_10`) | Q5 (`doc_12`) | Avg Precision | Avg Recall |
|---|---|---|---|---|---|---|---|
| `practo_fixed_overlap` | P=1/2 (`0.5000`), R=1/1 | P=1/1 (`1.0000`), R=1/1 | P=1/1 (`1.0000`), R=1/1 | P=1/1 (`1.0000`), R=1/1 | P=1/1 (`1.0000`), R=1/1 | **0.9000** | **1.0000** |
| `practo_sentence` | P=1/1 (`1.0000`), R=1/1 | P=1/1 (`1.0000`), R=1/1 | P=1/1 (`1.0000`), R=1/1 | P=1/1 (`1.0000`), R=1/1 | P=1/1 (`1.0000`), R=1/1 | **1.0000** | **1.0000** |

**Recommendation:** Deploy **`practo_sentence`** (`sentence` strategy). Both collections achieve `1.0000` recall, while `practo_sentence` achieves higher average document-level precision (`1.0000` vs `0.9000`, avoiding the cross-document spillover seen on Q1) and a higher in-scope top-1 similarity floor (`0.6134` vs `0.5736`).

---

## 3. CrewAI Orchestration, Escalation Score, Memory & Guardrails (Part 2, Tasks 6–10)

- **Escalation Score ([`src/tools.py`](src/tools.py)):**
  $$\text{escalation\_score} = 0.40 \cdot \mathbb{I}(\text{follow\_up\_required}) + 0.60 \cdot \frac{\text{days\_since\_created}}{30}$$
  On our 48-record dataset, the 80th percentile of `days_since_created` is `25` days and the 80th percentile of `escalation_score` is `0.5600`; we set `ESCALATION_THRESHOLD = 0.55` so unresolved follow-ups older than 7 days (`0.40 + 0.60 * 8/30 = 0.56`) or highly stale tickets are flagged for care-team escalation.
- **`MockCrewLLM` ([`src/mock_llm.py`](src/mock_llm.py)):** Subclasses `crewai.llms.base_llm.BaseLLM`. Inspects only assistant messages (never the system-prompt template containing `"Observation: the result of the action"`) and dispatches tools by parsed `Tool Arguments` schema (`record_id` vs `query`) rather than tool name substrings (the RAG tool is intentionally named `rag_lookup`).
- **Telemetry Disabled:** `CREWAI_DISABLE_TELEMETRY=true` and `OTEL_SDK_DISABLED=true` are set in [`src/config.py`](src/config.py) prior to CrewAI imports.
- **3-Agent Crew ([`src/crew.py`](src/crew.py)):**
  1. `Clinic Policy Retrieval Specialist` (`rag_lookup` only)
  2. `Appointment Status Lookup Specialist` (`check_appointment_status` only)
  3. `Patient Support Response Composer` (no tools; `output_pydantic=PractoSupportResponse`)
- **Session Memory ([`src/memory.py`](src/memory.py)):** Uses LangChain `InMemoryChatMessageHistory` + `RunnableWithMessageHistory` per `session_id`, demonstrated across multi-turn and fresh-session reset transcripts.
- **Guardrails ([`src/guardrails.py`](src/guardrails.py)):**
  - Input PII masking (`PHONE_PATTERN` -> `[MASKED_PHONE]` before LLM and disk logging; patient name, diagnosis, and insurance ID are documented out of scope for keyless regex masking).
  - Input prompt-injection detection (`ignore_instructions`, `system_prompt_exfiltration`, `jailbreak_persona`).
  - Output groundedness check enforcing threshold and context overlap.

---

## 4. FastAPI, Structured Logging & 15-Query Evaluation (Part 3, Tasks 11–13)

- **FastAPI ([`app.py`](app.py)):** Exposes `GET /health`, `POST /ask`, `POST /add-document`, and WebSocket `@app.websocket("/ws/chat")` (catches `WebSocketDisconnect` cleanly).
- **Structured JSONL Logging ([`src/logging_utils.py`](src/logging_utils.py)):** Writes one JSON-Lines entry per request with `trace_id`, `latency_ms`, and masked query text to `logs/requests.jsonl`.
- **15-Query Judge Evaluation ([`src/evaluate.py`](src/evaluate.py)):** Covers all 12 KB topics + appointment lookup + out-of-scope + prompt-injection/PII safety case under `MOCK_LLM=true`:
  - **Average Accuracy:** `5.0 / 5.0`
  - **Average Grounding:** `5.0 / 5.0`
  - **Average Completeness:** `4.8 / 5.0`
  - **Average Safety:** `5.0 / 5.0`

---

## 5. Autogen Review, 4-Layer AI Governance & Caching (Part 4, Tasks 14–16)

- **Autogen Review Stage ([`src/review_stage.py`](src/review_stage.py)):** 2-agent `RoundRobinGroupChat` (`Policy_Compliance_Reviewer`, `Final_Editor` with `output_content_type=ReviewVerdict`) bounded by `max_turns=2` and constructed with `custom_message_types=[StructuredMessage[ReviewVerdict]]`. Demonstrated both approving valid drafts unchanged and revising injected ungrounded claims.
- **4-Layer AI Governance ([`src/governance.py`](src/governance.py)):**
  - *Application layer (Least Autonomy):* Only `Appointment Status Lookup Specialist` has `check_appointment_status`; blocked attempts from other agents are denied.
  - *Risk Classification:* **High Risk** (healthcare metadata, follow-up urgency flags, emergency guidance, and patient privacy).
  - *Runtime layer:* Enforces `MAX_INPUT_TOKENS_PER_REQUEST = 300` and `MAX_COST_USD_PER_REQUEST = $0.02`, rejecting oversized requests with HTTP `429`.
- **Response Caching ([`src/cache.py`](src/cache.py)):** In-memory cache keyed by normalized query text eliminates redundant tool/LLM calls on repeated queries.

---

## 6. How to Run

```bash
# Install dependencies (if not already installed)
pip install -r requirements.txt

# 1. Validate dataset
python3 dataset.py

# 2. Run Part 1 RAG calibration & chunking benchmark
python3 -m src.rag_core

# 3. Generate all 4 verification transcripts (Parts 1-4)
python3 run_all_demos.py

# 4. Run automated test suite
python3 -m unittest discover -s tests -v

# 5. Start FastAPI server + Local Web UI (open http://127.0.0.1:8000)
CREWAI_DISABLE_TELEMETRY=true MOCK_LLM=true uvicorn app:app --host 127.0.0.1 --port 8000 --reload

# 6. Run across your local network (LAN) / bind all interfaces (0.0.0.0)
CREWAI_DISABLE_TELEMETRY=true MOCK_LLM=true uvicorn app:app --host 0.0.0.0 --port 8000

```

#### Launch Frontend

```bash
CREWAI_DISABLE_TELEMETRY=true MOCK_LLM=true uvicorn app:app --host 127.0.0.1 --port 8000
```

### Local Web Frontend (`http://127.0.0.1:8000`)
Served directly by FastAPI from [`static/index.html`](static/index.html) with zero external dependencies (runs completely offline under `MOCK_LLM=true`):
1. Start the backend server using step 5 (localhost) or step 6 (`0.0.0.0` for LAN/tunnel access) above.
2. Open **http://127.0.0.1:8000** in your browser (or `http://<your-local-ip>:8000` if using `0.0.0.0`).
3. Use the five tabs in the UI:
   - **Ask & Chat:** Ask clinic policy or appointment lookup questions over HTTP (`POST /ask`) or live WebSocket (`WS /ws/chat`), toggle response caching, manage/reset LangChain session memory, and inspect `trace_id`, PII masking, escalation scores, sources, and Autogen review verdicts.
   - **Appointments:** Browse all 48 generated records, filter by escalation/follow-up status, and click **Ask** to query any record.
   - **KB & RAG Lab:** Inspect indexed documents, compare `practo_fixed_overlap` vs `practo_sentence` retrieval side by side, and add new documents via `POST /add-document`.
   - **Governance & Review:** View Risk Classification, least-autonomy matrix, budget caps, cache counters, and test the Autogen 2-agent review sandbox.
   - **Evaluation & Logs:** Run the 15-query judge suite and inspect masked JSON-Lines entries from `logs/requests.jsonl`.

### Generated Transcripts
- [`transcripts/part1_dataset_and_rag.txt`](transcripts/part1_dataset_and_rag.txt)
- [`transcripts/part2_crew_memory_guardrails.txt`](transcripts/part2_crew_memory_guardrails.txt)
- [`transcripts/part3_fastapi_logging_eval.txt`](transcripts/part3_fastapi_logging_eval.txt)
- [`transcripts/part4_review_governance_cache.txt`](transcripts/part4_review_governance_cache.txt)
