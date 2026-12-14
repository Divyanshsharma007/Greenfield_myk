"""
Greenfield Motors service-booking chatbot (package root).

Package map - each folder has ONE job (Single Responsibility):

    config.py      file paths + settings read from .env
    file_utils.py  atomic JSON/bytes writes (shared by booking storage and the FAISS index)
    booking/       business rules: services, slots, validation, drafts, saving bookings
    rag/           Retrieval-Augmented Generation: KB loader, chunking, embeddings, FAISS, MMR,
                   keyword fallback and the semantic FAQ cache
    agent/         the LangGraph agent: sessions, guards, tools, prompt, model, chat service
    guardrails/    input moderation and output checks (PII, grounding)
    evaluation/    offline RAG evaluation (`python -m greenfield.evaluation`)
    api/           FastAPI app (HTTP endpoints + request/response schemas)
    container.py   the "composition root": builds the objects and plugs them together

Dependencies only point one way:  api -> agent -> (rag, booking, guardrails) -> rag.loader -> config.
Nothing in booking/ or rag/ knows that an LLM or a web server exists.
"""
