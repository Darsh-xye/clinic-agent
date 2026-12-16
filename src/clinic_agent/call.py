"""One phone call = one LangGraph thread.

The terminal chat uses this now; the voice pipeline (Phase 4) will use it the same
way: start() when the call connects, say() for each caller turn.
"""

import time

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from clinic_agent.graph import CallState, Context, new_call


class Call:
    def __init__(
        self,
        graph,
        context: Context,
        call_id: str,
        caller_phone: str | None = None,
    ) -> None:
        self._graph = graph
        self._context = context
        self.call_id = call_id
        self._caller_phone = caller_phone
        # thread_id tells the checkpointer whose saved state to load and update.
        self._config = {"configurable": {"thread_id": call_id}}
        self.state: CallState | None = None
        self.last_turn_ms = 0  # how long the last turn took: the target is under 1500

    async def start(self) -> str:
        """Run the graph with no caller message: the agent greets."""
        initial = new_call(self.call_id, self._caller_phone, self._context.clinic.default_lang)
        return await self._run(initial)

    async def say(self, text: str) -> str:
        """One caller turn: returns what the agent says back."""
        if self.ended:
            raise RuntimeError("the call has ended")
        saved = await self._graph.aget_state(self._config)
        if saved.interrupts:
            # The graph is paused at interrupt() (the confirm step): resume it there.
            return await self._run(Command(resume=text))
        return await self._run({"messages": [HumanMessage(text)]})

    @property
    def ended(self) -> bool:
        return bool(self.state and self.state["call_ended"])

    async def _run(self, graph_input) -> str:
        started = time.perf_counter()
        self.state = await self._graph.ainvoke(graph_input, self._config, context=self._context)
        self.last_turn_ms = round((time.perf_counter() - started) * 1000)
        return self.state["messages"][-1].text
