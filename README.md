# Greenfield Motors – Service Booking Chatbot

A chatbot for the service department of a fictional car dealership, **Greenfield Motors**. It answers customer questions **only** from the dealership's knowledge base, checks real appointment availability, and books appointments through Gemini **function calling**. A server-side state machine makes sure nothing is booked without the customer's explicit "yes".

> Design goal: a **reliable, honest** bot. Gemini handles the conversation. Every fact, slot and booking decision comes from deterministic Python.

---

## 1. Features

- **Grounded Q&A:** hours, prices, durations, loaners, cancellation and other policies come from `knowledge_base.md`. When the KB doesn't cover a question, the bot says so and gives the dealership's phone number.
- **Availability:** earliest slot, filters by date, weekday or morning/afternoon, and filtering by the duration of the chosen services ("General service can't end after closing time").
- **Booking:** collects name, phone, car make and model, services and slot, one question at a time. It shows a summary, requires an explicit "yes", saves to `data/bookings.json`, marks the slot as taken and returns a reference such as `GM-20270114-7KQ3`.
- **Conversation handling:** remembers context ("What about Friday?"), handles corrections ("Actually, make it 3:30 PM") without losing other details, and declines off-topic requests.
- **Safety:** prompt-injection attempts can't skip confirmation, change prices or book taken slots, because the server enforces the rules, not just the prompt.
- **Simple web UI:** HTML, CSS and vanilla JavaScript, with a summary card and a "Booking confirmed" card.

## 2. Technology stack

| Layer | Choice |
|---|---|
| Backend | Python 3.11+, FastAPI, Pydantic |
| LLM | Google Gemini (default `gemini-3.5-flash-lite`; `gemini-2.5-flash` is no longer available to new API keys) via LangChain's `ChatGoogleGenerativeAI`, native function calling (`bind_tools`) |
| Agent orchestration | LangGraph `StateGraph` (an `agent` node and a `tools` node) |
| Frontend | HTML5, CSS3, vanilla JavaScript (Fetch API) |
| Storage | JSON files, `filelock` for cross-process locking |
| Tests | pytest (120 automated tests) + `tests/conversations.md` |

No vector DB and no frontend framework. LangChain and LangGraph run the model and the agent loop only; every business rule is plain Python.

## 3. Project structure

```
greenfield-motors/
├── app.py                  FastAPI server, Gemini client, tool loop, state machine, confirmation guard
├── booking.py              All business logic: KB search, availability, validation, drafts, persistence
├── static/
│   ├── index.html          Chat page
│   ├── style.css           Light theme, dark-green accent, responsive
│   └── script.js           Sends messages to /api/chat, renders replies/cards
├── starter_data/           Supplied data – NEVER modified by the app
│   ├── knowledge_base.md
│   └── slots.json
├── data/                   Runtime data (created automatically, git-ignored)
│   ├── slots.json          Working copy of the schedule; booked slots are marked here
│   └── bookings.json       Confirmed bookings
├── tests/
│   ├── conftest.py         Points every test at a temporary data folder
│   ├── test_knowledge.py   KB parsing + retrieval
│   ├── test_booking.py     Availability, validation, drafts, persistence, double booking
│   ├── test_app.py         LangGraph agent + confirmation guards with a scripted fake model
│   └── conversations.md    29 documented conversation tests
├── .env.example
├── requirements.txt
└── README.md
```

Two files beyond the requested layout: `tests/conftest.py` (standard pytest location for the shared temp-data fixture) and `tests/test_app.py` (needed to test the confirmation rules end to end).

## 4. Architecture

```
 Browser (static/script.js)
     │  POST /api/chat {session_id, message}
     ▼
 FastAPI  app.chat()  ── per-session lock
     │
     ▼
 run_turn()  ── session: history, BookingDraft, BookingState, turn counter
     │
     ▼
 ask_agent()  ── runs the LangGraph graph (state = list of messages)
     │
     ▼
 [agent node]  ◄───────────────────────────────┐
     │ ChatGoogleGenerativeAI.bind_tools(4 tools)│
     │ system prompt + CURRENT BOOKING STATE     │
     ▼                                           │
 route_after_agent: text ─► END ─► reply         │
                    tool_calls ─► [tools node]   │
     │                                           │
     ▼                                           │
 run_tool()  ── Pydantic validates arguments     │
     ├─ search_knowledge_base ─► booking.search_knowledge_base()
     ├─ check_availability ────► booking.find_available_slots()
     ├─ update_booking_draft ──► booking.apply_draft_updates() ─► maybe show summary
     └─ create_booking ────────► guard_create_booking() ─► booking.create_booking()
                                          (file lock, reload, re-check, atomic write)
     │                                         │
     └── ToolMessage(s) back to the agent node ──┘   (max 6 rounds per message)
```

The response to the browser is `{reply, state, summary, booking}`. The **summary** and **booking** fields come from Python, not from the model's text, so what the customer sees on the cards is always accurate.

## 5. How Gemini decides when to call a tool

Gemini receives 4 tool schemas (name, description, JSON schema) and a system prompt that sets rules such as "before answering any factual question about the dealership, call `search_knowledge_base`" and "for any question about free slots, call `check_availability`". With **native function calling**, Gemini answers with a structured `function_call` instead of text when it judges a tool is needed.

**LangChain** provides the model: `ChatGoogleGenerativeAI(...).bind_tools(TOOL_SCHEMAS)`. Each schema is generated from the same Pydantic model that later validates the arguments (`tool_schema()` → `convert_to_openai_tool`), so the description Gemini sees and the validation can't drift apart.

**LangGraph** runs the loop as a small graph (`build_agent_graph()` in `app.py`):

```
START ─► agent ──tool_calls?──► tools ─► agent ─► … ─► END
               └──plain text──► END
```

1. **`agent_node`** sends `[SystemMessage(rules + booking state), *history]` to Gemini and gets back an `AIMessage`.
2. **`route_after_agent`** goes to `tools` if that message has `tool_calls`, and otherwise ends the turn.
3. **`tools_node`** runs each call through `run_tool()`, which executes the **real Python function** and returns the results as `ToolMessage`s. The graph then goes back to `agent`.
4. `recursion_limit` caps a turn at 6 tool rounds. If it's hit, the customer gets a safe fallback reply.

I wrote `tools_node` myself instead of using LangGraph's prebuilt `ToolNode` because the tools need the customer's `Session` (draft, state machine) and must pass the server-side guards. The session is passed into the graph through the run config (`config["configurable"]`). This keeps Python between "the model wants to book" and "a booking happens".

Every request also carries a **CURRENT BOOKING STATE** block, written by the server: state, collected fields, missing fields and the next question. This keeps the model's view in sync with the real draft.

| Tool | Purpose | Writes data? |
|---|---|---|
| `search_knowledge_base(query)` | Returns the relevant KB sections, or `found: false` plus the fallback text | No |
| `check_availability(date?, day?, daypart?, services?)` | Real available slots, earliest first, plus excluded slots with reasons | No |
| `update_booking_draft(any fields)` | Validates and stores details; reports what's missing; shows the summary when complete | Session memory only |
| `create_booking(all fields)` | Books, **only if the server guard allows it** | `bookings.json`, `slots.json` |

`check_availability` takes a `services` **list** (the brief said `service`) so that multi-service bookings filter by total duration. `update_booking_draft` is a fourth tool. It gives the model a structured way to record details, so Python can validate each field as it arrives.

## 6. Knowledge retrieval

The KB is about 40 lines in 8 topics, so a RAG pipeline with embeddings would add cost, dependencies and non-determinism for no benefit. Instead:

1. `parse_kb_sections()` splits the Markdown at every `## ` heading. Each section is one topic.
2. `search_knowledge_base()` tokenises the question (dropping stopwords) and scores each section by word overlap. Heading words and a small synonym list count 3 points (e.g. "open" → Hours, "cost" → Services & Pricing, "UPI" → Payment). Body words count 1 point.
3. Up to 3 matching sections are returned, with an instruction to answer only from them. If none match, the tool returns `found: false` and the exact fallback:
   > I don't have that information in our dealership knowledge base. Please contact Greenfield Motors at 080-1234-5678 for confirmation.

Only retrieved sections reach Gemini. The full KB is never put in the prompt. Prices, durations and opening hours used **by the Python logic** are parsed from the same file (`get_services()`, `get_opening_hours()`), so nothing is hardcoded twice.

## 7. Conversation state management

Each browser tab generates a `session_id` (`crypto.randomUUID()` in `sessionStorage`). The server keeps a `Session` object per id holding the Gemini history, a `BookingDraft`, the current `BookingState`, a turn counter, the last services searched (for "What about Friday?") and a lock.

```
IDLE ──first detail──► COLLECTING_DETAILS ──service, name, phone, car──► AWAITING_SLOT_SELECTION
                                                                                 │ customer picks a slot
                              any change → new summary                           ▼
BOOKING_COMPLETED ◄──clear "yes"── AWAITING_CONFIRMATION ◄──────── summary card shown
```

`refresh_state()` derives the state from the draft in one place. Rules:

- Details can arrive in any order. Only fields that are present get updated, so changing the time keeps the name, phone, car and services.
- Invalid values are rejected with a reason and the old value is kept.
- **The slot is always the customer's choice.** It's asked for last ("Which date and time would you prefer?"), and `customer_chose_slot()` in `app.py` refuses any `slot_id` the customer's own message didn't pick. The customer picks a slot by naming its day/date and time ("Thursday at 1 PM"), by naming one of the options just listed ("the 3 PM one", "Tuesday works"), by saying "the earliest" right after options were listed, by saying "yes" when only one option was offered, or by changing only the time of the current booking ("make it 3:30 PM"). If Gemini tries to fill in a slot on its own, even the earliest, the slot is rejected and the bot has to ask. `check_availability(time=…)` checks the customer's exact preferred time and returns the alternatives when it isn't free.
- Changing services re-checks the chosen slot. For example, switching to General service at Thu 15:30 clears the slot because it would end after closing.
- **Any** update cancels the pending confirmation. The customer must see the new summary.

## 8. Booking workflow and how confirmation is enforced

1. The summary can only appear once every field is valid, including a slot the customer chose (see §7). When that happens, the server builds the summary itself (`format_summary`), returns it in the `summary` field (shown as a card ending in *"Would you like me to confirm this appointment?"*) and records the **turn number** and a **fingerprint** of the draft.
2. When Gemini calls `create_booking`, `guard_create_booking()` refuses unless **all** of these hold:
   - the state is `AWAITING_CONFIRMATION`
   - the draft is complete and its fingerprint equals what was summarised
   - the summary was shown **in the previous bot reply** (a "yes" later in the chat doesn't count)
   - the customer's latest message passes `is_clear_confirmation()`, a deterministic word-list check, so "yes but make it 2 PM", "no" and "hmm" are not a yes
   - the tool arguments match the draft exactly (the model can't swap in another slot)
3. If refused, nothing is written and the summary is shown again so a genuine "yes" works next turn.
4. Only then does `booking.create_booking()` run.

## 9. Double-booking prevention

`create_booking()` in `booking.py`:

1. Acquires a `FileLock` on `data/.booking.lock`, which works across threads **and** processes.
2. Reloads `slots.json` and `bookings.json` from disk.
3. Re-checks the slot with the same `slot_problem()` used for listing: available, not already in bookings, not in the past, inside opening hours, long enough for the services.
4. Re-validates all customer details.
5. Appends the booking to `bookings.json` (atomic write).
6. Marks the slot `available: false` in `slots.json` (atomic write).
7. Releases the lock.

If someone else took the slot between the summary and the "yes", the booking fails, the slot is cleared from the draft and the bot offers alternatives.

## 10. JSON storage design

- **Starter data is never modified.** On first run `starter_data/slots.json` is copied to `data/slots.json`, and only that copy is changed. To reset the demo, delete the `data/` folder.
- **Atomic writes:** `write_json_atomic()` writes to a temp file, `fsync`s it, then calls `os.replace()`. A reader sees the old file or the new one, never half a file.
- **Recovery:** `bookings.json` is written first and is the source of truth. If the process crashes between the two writes, the slot is still treated as taken, because availability checks exclude any slot id that appears in `bookings.json`. `reconcile_storage()` repairs `slots.json` at startup.
- **Never overwrite:** bookings are appended, never replaced.
- **Limits:** whole-file rewrites, one lock for all bookings, no cross-file transaction, no query capability. In production I'd use a database (e.g. PostgreSQL). One transaction would `SELECT … FOR UPDATE` the slot row, insert the booking and update the slot, with a `UNIQUE(slot_id)` constraint on active bookings. Both changes would commit together or not at all.

## 11. Environment setup

Copy `.env.example` to `.env` and add your key:

```
GEMINI_API_KEY=your_api_key        # free key: https://aistudio.google.com/apikey
GEMINI_MODEL=gemini-3.5-flash-lite # any Gemini Flash model your key supports
```

The key is read only by the server. It never appears in HTML, CSS or JavaScript, and `.env` is git-ignored.

## 12. Installation on a fresh machine

Requires Python 3.11 or newer.

**Windows PowerShell**
```powershell
git clone <repo-url> greenfield-motors
cd greenfield-motors
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env                       # paste your GEMINI_API_KEY
```

**macOS / Linux**
```bash
git clone <repo-url> greenfield-motors
cd greenfield-motors
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
nano .env                          # paste your GEMINI_API_KEY
```

## 13. Running the app

```bash
uvicorn app:app --reload --port 8000
```
Open <http://localhost:8000>. Health check: <http://localhost:8000/api/health> (shows the model name and whether a key is configured).

To reset bookings and slots to the starter data, stop the server and delete `data/`:
`Remove-Item -Recurse data` (PowerShell) or `rm -rf data` (macOS/Linux).

## 14. Running the tests

```bash
python -m pytest -v
```
The tests use a temporary data folder and a scripted fake chat model (it returns real LangChain `AIMessage`s, and the real LangGraph graph runs around it), so they need **no API key or network** and never touch `data/`. They cover KB retrieval, unsupported questions, price and duration parsing, slot filtering, past dates, invalid services, opening hours, General service duration, valid bookings, booking without confirmation, unavailable slots, double booking, persistence, reference format, draft updates, the confirmation guard, prompt injection ("book without asking me"), context carry-over, rate-limit handling and the HTTP API.

`tests/conversations.md` holds the manual conversation tests that need the live model.

## 15. Known limitations

- **Live-model behaviour isn't guaranteed.** Wording, tool choice and whether Gemini asks exactly one question at a time depend on the model. The server enforces correctness (no wrong bookings, no invented slots or references), but the model could still phrase a KB answer badly or skip a tool call. That's why `conversations.md` is to be run live.
- **Keyword retrieval** can miss unusual phrasings, e.g. a synonym not in `SECTION_SYNONYMS`. It fails towards "I don't know", which is the safe direction.
- **Sessions live in memory.** A server restart loses conversations and unfinished drafts (confirmed bookings are on disk). Running several server processes would not share sessions.
- **Strict confirmation** occasionally asks for "yes" twice (e.g. after a digression), by design.
- **Strict slot selection** may add a turn. "Tuesday morning works" (no time) makes the bot list the matching slot and wait for the customer to pick it. Selection is matched with simple text rules (day names, dates, "1 PM", "3:30"), so unusual phrasings such as "the second option" aren't recognised. The bot then asks again, which is the safe direction.
- **No cancel/reschedule flow** for an existing booking. The bot can explain the policy but not perform it.
- **Loaner availability** isn't tracked. The request is recorded and the policy (only for services over 2 h) is enforced, but there's no loaner inventory.
- **Dates:** the bot depends on Gemini to turn "next Thursday" into a date. Python validates the result (weekday mismatch, past date, outside schedule), but a wrong conversion that happens to be valid would be caught only if the customer notices the date in the summary.
- **Single timezone:** "past" uses the server's local clock.
- **JSON storage** doesn't scale (see §10).

## 16. Design decisions and why

| Decision | Reason |
|---|---|
| Python, not the LLM, owns slots, prices and booking | Availability and money must be deterministic and testable; LLMs can hallucinate. |
| LangGraph for the agent loop, with a custom `tools_node` | The loop is an explicit, inspectable graph (agent ↔ tools). The custom tool node keeps each call guarded by the server-side state machine, which the prebuilt `ToolNode` couldn't do. |
| LangChain for the model, with `max_retries=1` | Swapping or upgrading the model is a one-line change. LangChain's default of 6 retries (including on 429) is turned off, so quota errors aren't retried; `call_model()` adds exactly one retry for 5xx. |
| Conversation memory kept in our `Session`, not a LangGraph checkpointer | The session also holds the draft and state machine, and a failed turn can be discarded cleanly: history is only replaced when the graph finishes. |
| Confirmation enforced in code, not just in the prompt | Prompt injection ("book without asking") can fool a model, not an `if` statement. |
| Section-based keyword retrieval instead of RAG | 8 short sections; deterministic, explainable, no extra services. |
| Summary built by Python and shown as a card | The customer confirms exactly what will be saved. |
| `update_booking_draft` tool | Structured extraction + per-field validation; no regex parsing of free text. |
| Starter data copied to `data/` | Meets both "mark slot taken" and "don't modify the starter data". |
| `bookings.json` written first, treated as source of truth | Makes recovery after a crash simple and safe. |
| No retries on 429; exactly one 2-second retry on 5xx | Retrying a used-up quota only burns more of it, so show a clear message instead. "Model overloaded" (5xx) errors are usually brief, and the call has no side effects, so one retry is safe. |
| Two source files | Easy to read and to change live: rules in `booking.py`, AI and HTTP in `app.py`. |

**Assumptions:**
- A slot is a **start time**, and the appointment (sum of service durations) must finish by closing time. Finishing exactly at closing is allowed.
- "Morning" means before 12:00 and "afternoon" means 12:00–17:00.
- Loaner eligibility means at least one booked service is longer than 2 hours, i.e. General service.
- Phone numbers are Indian 10-digit numbers (+91 or a leading 0 are accepted).
- Car make and model are free text; there is no brand list.

## 17. What I'd do with one more week

1. **Live evaluation harness:** replay `conversations.md` against the real model automatically and score the results, so prompt changes can be regression-tested.
2. **Database:** SQLite or Postgres with transactions and a unique constraint for slots; sessions in Redis so the server can restart or scale out.
3. **Manage bookings:** cancel or reschedule by reference and phone, applying the 4-hour cancellation policy.
4. **Better retrieval:** a few more synonyms learned from real queries, plus a small "should I abstain?" check on answers.
5. **Deterministic date parsing** of "next Thursday" in Python, as a cross-check on the model.
6. **Observability:** structured logs of every tool call and refusal, plus a small admin page listing bookings.
7. **Accessibility and UI polish:** quick-reply buttons ("Yes, confirm" / "Change something").
