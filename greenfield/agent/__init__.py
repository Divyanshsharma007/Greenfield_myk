"""
The conversational agent (LangChain + LangGraph), one responsibility per module:

    session.py       Session memory, TurnContext and the booking state machine
    guards.py        deterministic rules the LLM cannot bypass (slot choice, "yes", booking)
    tools.py         the 4 LangChain StructuredTools + ToolNode error handler
    prompts.py       the ChatPromptTemplate (rules + live booking state)
    llm.py           Gemini chat model, .with_retry on 5xx, friendly error messages
    graph.py         LangGraph: agent node <-> prebuilt ToolNode loop
    replies.py       deterministic fallback replies, invented-reference filter
    faq_policy.py    when the semantic FAQ cache may be read / written
    chat_service.py  one customer message end to end (cache -> agent -> cache)
"""
