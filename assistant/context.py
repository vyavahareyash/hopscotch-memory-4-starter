"""Context control: what the model sees on each call (Memory 4).

The checkpointer (Memory 3) saves the whole thread and loads it back every turn.
Without a limit, every turn sends more tokens than the one before. This module
holds the two tools that put the limit back:

- ``trim_for_model``: send only the newest messages that fit a token budget.
  The saved thread does not change. Older messages are still in the checkpoint;
  the model just does not see them.
- ``summarise``: a graph node that folds old messages into a running summary and
  deletes them from the state with ``RemoveMessage``. The saved thread gets
  smaller, and the facts survive in the summary.
"""

from langchain_core.messages import RemoveMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately

from assistant.config import KEEP_LAST, MAX_CONTEXT_TOKENS, llm
from assistant.prompts import SUMMARY_PROMPT


# ---------------------------------------------------------------------------
# Trimming
# ---------------------------------------------------------------------------
def trim_for_model(messages: list) -> list:
    """Return the newest messages that fit MAX_CONTEXT_TOKENS, as a valid history.

    start_on="human": the trimmed list never starts with a tool result whose
    tool request was cut off. end_on: it ends where the agent is called, after a
    human message or a tool result.
    """
    trimmed = trim_messages(
        messages,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=MAX_CONTEXT_TOKENS,
        start_on="human",
        end_on=("human", "tool"),
    )
    if trimmed:
        return trimmed
    # One turn is larger than the whole budget: keep that turn, from its question.
    last_human = max(i for i, m in enumerate(messages) if m.type == "human")
    return messages[last_human:]


# ---------------------------------------------------------------------------
# Summarising
# ---------------------------------------------------------------------------
def cut_point(messages: list, keep_last: int = KEEP_LAST) -> int:
    """Index of the first message to keep word for word.

    The cut is moved back to a human message, so a tool request and its tool
    result are never split between the summary and the kept messages.
    """
    target = max(len(messages) - keep_last, 0)
    for i in range(target, -1, -1):
        if messages[i].type == "human":
            return i
    return 0


def as_text(messages: list) -> str:
    """Write messages as a plain transcript for the summary prompt."""
    lines = []
    for m in messages:
        if m.type == "ai" and m.tool_calls:
            calls = ", ".join(f"{c['name']}({c['args']})" for c in m.tool_calls)
            lines.append(f"assistant asked for tools: {calls}")
        elif m.type == "tool":
            lines.append(f"tool result: {str(m.content)[:600]}")
        elif m.type == "human":
            lines.append(f"parent: {m.content}")
        else:
            lines.append(f"assistant: {m.content}")
    return "\n".join(lines)


def summarise(state: dict) -> dict:
    """Node: fold the older messages into the running summary, then delete them.

    Returns:
        A state update with the new ``summary`` and one ``RemoveMessage`` per
        deleted message. The add_messages reducer removes them from the thread,
        so the next checkpoint is smaller.
    """
    messages = state["messages"]
    cut = cut_point(messages)
    if cut == 0:
        return {}
    old = messages[:cut]

    notes = state.get("summary", "")
    request = (f"Current notes:\n{notes}\n\n" if notes else "") + f"New messages:\n{as_text(old)}"
    summary = llm.invoke([SystemMessage(SUMMARY_PROMPT), ("human", request)]).content

    return {"summary": summary, "messages": [RemoveMessage(id=m.id) for m in old]}


def summary_message(summary: str) -> list:
    """The summary as a system message for the model, or nothing if there is none yet."""
    if not summary:
        return []
    return [SystemMessage(f"Notes from earlier in this chat (trust these facts):\n{summary}")]
