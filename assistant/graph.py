"""The LangGraph agent, persisted by a checkpointer (Memory 3), with context control (Memory 4).

Each request runs this graph once:

    START -> agent -> (tools -> agent)* -> [summarise] -> END

What changed from Memory 2:

- ``load_memory`` and ``save_memory`` are gone. The checkpointer saves the whole
  state after every step and loads it back at the start of the next call, keyed
  by ``config["configurable"]["thread_id"]``.
- The state is plain ``MessagesState``. Each call adds only the new question;
  the earlier messages come back from the checkpoint.
- Tool calls and tool results are now saved too, because they are part of state.
- Memory 3 sent the whole saved thread to the model on every call.

What changed in Memory 4:

- The state adds a ``summary`` key next to ``messages``.
- ``agent`` sends the system prompt, the summary and a trimmed thread
  (``context.trim_for_model``) instead of the whole thread.
- After a final answer, ``summarise`` folds old messages into the summary and
  deletes them from the state, so the saved thread stops growing.
- MEMORY_STRATEGY in .env chooses none, trim or summary. A run can override it
  with ``config["configurable"]["memory_strategy"]`` (memory4/measure.py does).

The user ID still comes from the token, through config, and never from the model.
"""

from typing import Literal

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from assistant.checkpointer import make_checkpointer
from assistant.config import MEMORY_STRATEGY, SUMMARY_AFTER, llm
from assistant.context import summarise, summary_message, trim_for_model
from assistant.prompts import SYSTEM_PROMPT
from assistant.tools import TOOLS

# The model with the tool schemas attached, built once and reused for every request.
llm_with_tools = llm.bind_tools(TOOLS)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class State(MessagesState):
    """The messages, plus a running summary of the messages that were deleted."""

    summary: str


def strategy(config: RunnableConfig) -> str:
    """The context strategy for this run: from the config if given, else from .env."""
    return config["configurable"].get("memory_strategy", MEMORY_STRATEGY)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def agent(state: State, config: RunnableConfig):
    """Node: call the model with the system prompt, the summary and the thread.

    Returns:
        A state update that appends the model's reply: a final answer or a tool request.
    """
    messages = state["messages"]
    if strategy(config) != "none":
        # The saved thread does not change. Only what the model sees is cut.
        messages = trim_for_model(messages)
    # The system prompt and the summary are added on every call. The prompt is never saved;
    # the summary is saved in its own key, not as a message.
    prompt = [SystemMessage(SYSTEM_PROMPT)] + summary_message(state.get("summary", ""))
    response = llm_with_tools.invoke(prompt + messages)
    return {"messages": [response]}


def after_agent(state: State, config: RunnableConfig) -> Literal["tools", "summarise", "__end__"]:
    """Edge: run the tools if the model asked for any; otherwise summarise if the thread is long, then finish."""
    if state["messages"][-1].tool_calls:
        return "tools"
    # Summarise only after a final answer, so no tool request is left without its result.
    if strategy(config) == "summary" and len(state["messages"]) > SUMMARY_AFTER:
        return "summarise"
    return END


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph(checkpointer=None):
    """Assemble and compile the agent graph, with the checkpointer from ``checkpointer.py``.

    Args:
        checkpointer: Optional. memory4/measure.py passes an InMemorySaver so the
            comparison does not fill the Redis Cloud database.

    Returns:
        The compiled graph. Call it with
        ``graph.invoke({"messages": [HumanMessage(text)]}, config)``, where
        ``config["configurable"]`` holds ``thread_id`` and ``user_id``.
    """
    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("summarise", summarise)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", after_agent)
    graph.add_edge("tools", "agent")
    graph.add_edge("summarise", END)

    # The one line that adds persistence.
    return graph.compile(checkpointer=checkpointer or make_checkpointer())


# Built once when the copy starts, then reused for every request.
graph = build_graph()


# ---------------------------------------------------------------------------
# Self-test: python -m assistant.graph
# Expected: three answers. The jacket search uses the size and budget from the
# first message, "the second one" is added to the cart, and the saved thread
# holds the tool calls as well as the questions and answers.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uuid

    from langchain_core.messages import HumanMessage

    from assistant.config import redis_client
    from assistant.tools import cart_key

    redis_client.delete(cart_key("user_test"))  # Start from an empty cart on every run.
    # A fresh thread ID on every run, so the test never reads an old thread.
    config = {"configurable": {"user_id": "user_test", "thread_id": f"thread_try_{uuid.uuid4().hex[:6]}"}}
    questions = [
        "My son is 5 and wears 5-6Y. Keep each item under 1,500 rupees.",
        "Show me jackets.",
        "Add the second one.",
    ]
    for question in questions:
        # Only the new question goes in. The checkpointer brings back the rest.
        result = graph.invoke({"messages": [HumanMessage(question)]}, config)
        print("Q:", question)
        print("A:", result["messages"][-1].content, "\n")

    saved = graph.get_state(config).values["messages"]
    print("saved messages:", len(saved), "| by type:", {t: sum(m.type == t for m in saved) for t in ("human", "ai", "tool")})
    print("checkpoints in this thread:", len(list(graph.get_state_history(config))))
    print("strategy:", MEMORY_STRATEGY, "| summary:", graph.get_state(config).values.get("summary") or "(none yet: the thread is short)")
