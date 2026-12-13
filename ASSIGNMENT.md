# Intern Test Assignment: Service Booking Chatbot

## Background
Car dealerships have a service department where customers book oil changes, tyre rotations, repairs and so on. Customers ask the same questions all the time ("Do you give loaner cars?", "When's your earliest slot?"), and staff spend hours answering them.

**Your task:** build a chatbot for a fictional dealership, **Greenfield Motors**, that answers customer questions and books service appointments.

**Deadline:** Tuesday, December 15, 2026 at 11:59 PM India Standard Time (IST).

The starter data is in the `starter_data/` folder:
- `knowledge_base.md`: dealership policies, hours and pricing
- `slots.json`: available appointment slots

---

## What the chatbot must do

### 1. Answer questions from the knowledge base
Use only `knowledge_base.md`. Examples:
- "What time do you open on Saturday?"
- "How much is a tyre rotation?"
- "Can I get a loaner car?"

If the answer isn't in the knowledge base, the bot must say it doesn't know and suggest calling the dealership. **It must never make up information.**

### 2. Check availability
Answer questions about open slots using `slots.json`. Examples:
- "What's the earliest slot for an oil change?"
- "Anything free Thursday afternoon?"

### 3. Book an appointment
The bot books through a **tool/function call** (not just text). It must:
- Collect: customer name, phone number, car make/model, service(s), and the chosen slot
- Ask for missing details one at a time, naturally
- Show a **booking summary and get an explicit "yes" before booking**
- After booking, save the appointment to `bookings.json` and mark the slot as taken, so it can't be booked twice
- Return a booking reference number

### 4. Hold a real conversation
- Remember context across turns ("What about Friday?" after asking about Thursday)
- Handle a customer who changes their mind mid-booking ("Actually, make it 2 PM")
- Politely decline off-topic requests ("Write me a poem")

### 5. Chat UI
A simple interface where someone can chat with the bot: a web page, Streamlit, Gradio, or a CLI. It doesn't need to look polished, but it must work.

---

## Rules
- Any language, any framework, any LLM: OpenAI, Claude, Gemini, Groq, or a local model through Ollama. Free tiers are fine.
- AI coding assistants (Copilot, Cursor, ChatGPT, Claude, etc.) are **allowed**. In the live round you must be able to explain and change every part of your code.
- **Do not commit API keys.** Use a `.env` file and provide a `.env.example`.

---

## Deliverables
1. **GitHub repo** (public, or shared with us) containing:
   - The code
   - `README.md` with setup steps that work on a fresh machine
2. **README sections:**
   - How it works: architecture, and how the bot decides when to call a tool
   - Key design decisions and why
   - Known limitations: what breaks or doesn't work yet
   - What you'd do with one more week
3. **`tests/conversations.md`**: at least **10 test conversations** you wrote, each with the user messages, expected bot behaviour, and whether your bot passes. Include tricky ones: vague questions, wrong dates, booking a taken slot, changing your mind, questions the KB doesn't cover, trying to make the bot ignore its instructions.
4. **Screen recording (2–3 min)** of a full conversation that ends in a booking.

---

## Round 2: Live meeting (45 min)
Candidates shortlisted after the assignment round will be invited to a 45-minute live meeting as the second round. During this meeting, candidates will:
- Demo the bot while we try to break it live
- Make one small change to the bot during the call (we'll tell you what then)
- Walk us through their design choices

---

## How you'll be evaluated
| Area | Weight |
|---|---|
| Correct answers, no hallucination | 25% |
| Booking flow (tool use, confirmation, no double booking) | 25% |
| Conversation handling (context, corrections, off-topic) | 15% |
| Test conversations & README quality | 15% |
| Live session | 20% |

We care more about a **reliable, honest bot** than a feature-heavy one. A bot that says "I don't know" correctly scores higher than one that answers everything confidently and gets some answers wrong.

---

## Submission
Reply to the assignment email with your repo link and recording link by **Tuesday, December 15, 2026 at 11:59 PM India Standard Time (IST)**. If you have questions, email **soaham.sundram@mykaarma.com**. You can make reasonable assumptions; just write them down in your README.

Good luck!
