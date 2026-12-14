"""
Entry point for the web server:   uvicorn app:app --reload

All the code lives in the `greenfield` package (see greenfield/__init__.py for
the map). This file only configures logging and creates the FastAPI app.
"""

import logging

from greenfield.api import create_app

# One log format for the whole app: "INFO greenfield: tool search_knowledge_base(...) -> ..."
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# Reads .env, wires the chat service (FAISS retriever, FAQ cache, LangGraph agent)
# and returns the FastAPI app that uvicorn serves.
app = create_app()
