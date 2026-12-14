"""
The LangGraph agent: the "think -> use tools -> think" loop as an explicit graph.

    START -> agent --(asked for tools?)--> tools -> agent -> ... -> END
                   \\--(answered in text)--> END

Built from LangChain / LangGraph parts:
  * agent node  = `AGENT_PROMPT | model`  (ChatPromptTemplate chained to the
                  tool-bound Gemini model, wrapped in .with_retry);
  * tools node  = LangGraph's prebuilt `ToolNode`, which runs every tool call
                  of the last AIMessage and returns ToolMessages;
  * routing     = LangGraph's prebuilt `tools_condition` ("tools" or END).

The graph state is just the list of messages (MessagesState). The customer's
Session and this turn's TurnContext travel in the run config: ToolNode passes
that config on to the tools (see tools.py), so they can use the state machine
and the guards.

Each node returns {"messages": [new messages]}. MessagesState APPENDS them to
the existing list, so the list grows like a chat log:
    Human -> AI(tool_calls) -> Tool results -> AI(text)

The graph receives its collaborators (model client, tools, prompt) as
arguments instead of importing globals (Dependency Inversion), so tests can
run the REAL graph around a fake model.
"""

from __future__ import annotations

import logging
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from greenfield.agent.llm import LLMClient
from greenfield.agent.prompts import AGENT_PROMPT, prompt_variables
from greenfield.agent.replies import fallback_reply
from greenfield.agent.session import Session, TurnContext
from greenfield.agent.tools import tool_error_message

log = logging.getLogger("greenfield")

MAX_TOOL_ROUNDS = 6          # agent -> tools -> agent round trips allowed per message
# Each round is two graph steps (agent + tools), plus the final agent step.
RECURSION_LIMIT = 2 * MAX_TOOL_ROUNDS + 1


def build_agent_graph(
    llm: LLMClient,
    tools: list[BaseTool],
    prompt: ChatPromptTemplate = AGENT_PROMPT,
    variables: Callable[[Session], dict] = prompt_variables,
):
    """Create the two nodes, wire them together and compile the graph."""

    def agent_node(state: MessagesState, config: RunnableConfig) -> dict:
        """Ask the model what to do next, with a fresh system prompt (rules + booking state)."""
        session: Session = config["configurable"]["session"]
        # The prompt is filled on every call but the system message is never
        # stored in the history, so the history never holds an out-of-date state.
        chain = prompt | llm.model()
        reply = chain.invoke({**variables(session), "messages": state["messages"]})
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    # ToolNode validates the arguments against each tool's Pydantic schema, runs
    # the tools and turns any exception into a message via tool_error_message,
    # so a bad call becomes feedback for the model instead of a crash.
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=tool_error_message))
    graph.add_edge(START, "agent")                                 # always start with the model
    graph.add_conditional_edges("agent", tools_condition, ["tools", END])  # tools or finish
    graph.add_edge("tools", "agent")                               # after tools, back to the model
    return graph.compile()


def ask_agent(graph, session: Session, ctx: TurnContext, user_message: HumanMessage) -> str:
    """Run the graph for one customer message and update the session history."""
    # "configurable" carries our own objects into the nodes and tools;
    # "recursion_limit" caps how many steps the graph may take;
    # "max_concurrency": 1 makes ToolNode run several tool calls of one message
    # one after another, in order (by default it runs them in parallel threads,
    # and our tools change the shared Session: e.g. save a slot, then book it).
    config: RunnableConfig = {"configurable": {"session": session, "ctx": ctx},
                              "recursion_limit": RECURSION_LIMIT,
                              "max_concurrency": 1}
    previous = [*session.history, user_message]
    try:
        # Input: the whole conversation so far + the new customer message.
        final_state = graph.invoke({"messages": previous}, config)
    except GraphRecursionError:
        # The model kept calling tools without ever answering: stop safely.
        log.warning("Agent hit the tool-round limit; using a fallback reply.")
        reply = fallback_reply(ctx)
        session.history += [user_message, AIMessage(content=reply)]
        return reply

    messages = final_state["messages"]
    # Which tools did the model call this turn? (used by the FAQ cache policy)
    ctx.tools_called = [call["name"] for m in messages[len(previous):]
                        if isinstance(m, AIMessage) for call in m.tool_calls]
    reply = messages[-1].text.strip()   # .text joins the text parts of the final AIMessage
    if not reply:  # e.g. blocked by safety filters: keep the history valid
        reply = fallback_reply(ctx)
        messages[-1] = AIMessage(content=reply)
    # Only now (graph finished successfully) do we replace the stored history.
    session.history = messages
    return reply
