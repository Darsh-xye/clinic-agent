"""Wires the nodes into a graph.

    START ─► entry ─┬─ no messages yet ──────► greet ──────────────────────► END
                    ├─ emergency keywords ───► emergency ──────────────────► END
                    └─ otherwise ───► router ─┬─► faq ──────────────────────► END
                                              ├─► emergency ────────────────► END
                                              ├─► handoff ──────────────────► END
                                              └─► clarify ──────────────────► END

The graph runs once per caller turn and stops at END to wait for the caller.
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from clinic_agent.graph import nodes
from clinic_agent.graph.context import Context
from clinic_agent.graph.state import CallState


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    graph = StateGraph(CallState, context_schema=Context)

    graph.add_node("greet", nodes.greet)
    graph.add_node("router", nodes.router)
    graph.add_node("faq", nodes.faq)
    graph.add_node("emergency", nodes.emergency)
    graph.add_node("handoff", nodes.handoff)
    graph.add_node("clarify", nodes.clarify)

    graph.add_conditional_edges(START, nodes.entry, ["greet", "emergency", "router"])
    graph.add_conditional_edges(
        "router", nodes.after_router, ["faq", "emergency", "handoff", "clarify"]
    )
    for node in ["greet", "faq", "emergency", "handoff", "clarify"]:
        graph.add_edge(node, END)

    # The checkpointer saves CallState after every run, keyed by thread_id (= call_id).
    # In memory for now; Postgres (AsyncPostgresSaver) in Phase 2.
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
