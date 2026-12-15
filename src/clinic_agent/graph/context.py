"""Context: the things every node can use that are NOT part of the call's memory.

LangGraph passes it to nodes as `runtime.context`. It is given per run
(`graph.ainvoke(..., context=ctx)`) and is never saved by the checkpointer.
"""

from dataclasses import dataclass
from datetime import time
from typing import Protocol

from clinic_agent.db import Clinic, Doctor
from clinic_agent.llm import LLM


class ClinicData(Protocol):
    """The queries nodes use. `Database` implements it; tests can use a fake."""

    async def list_doctors(self, clinic_id: int) -> list[Doctor]: ...
    async def list_faq(self, clinic_id: int) -> dict[str, str]: ...
    async def doctor_hours(self, clinic_id: int) -> dict[int, list[tuple[int, time, time]]]: ...


@dataclass(frozen=True)
class Context:
    llm: LLM
    db: ClinicData
    clinic: Clinic  # loaded once when the call starts
