"""
Greenfield Motors service-booking chatbot (package root).

Package map - each folder has ONE job (Single Responsibility):

    config.py      file paths + settings read from .env
    knowledge/     reading and parsing knowledge_base.md
    booking/       business rules: services, slots, validation, drafts, saving bookings
    rag/           Retrieval-Augmented Generation: chunking, embeddings, FAISS, MMR,
                   keyword fallback and the semantic FAQ cache
    agent/         the LangGraph agent: sessions, guards, tools, prompt, model, chat service
    api/           FastAPI app (HTTP endpoints + request/response schemas)
    container.py   the "composition root": builds the objects and plugs them together

Dependencies only point one way:  api -> agent -> (rag, booking) -> knowledge -> config.
Nothing in booking/ or rag/ knows that an LLM or a web server exists.
"""
