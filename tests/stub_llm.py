"""A fake LLM for tests: no network, no key, same answer every run.

Each test says what the router should decide. Replies are numbered ("reply 1",
"reply 2", ...), and every call is recorded so tests can check what the LLM was told.
"""

from clinic_agent.llm import RagAnswer, RouteDecision


class StubLLM:
    def __init__(self, *routes):
        """StubLLM(("faq", "hinglish"), ("book", "en")): the router decides faq/hinglish
        on the 1st turn and book/en on the 2nd. Pass an exception to make that turn fail."""
        self.routes = [
            RouteDecision(intent=r[0], lang=r[1]) if isinstance(r, tuple) else r for r in routes
        ]
        self.fail_replies = False
        # What answer() returns: set these in a test to script the FAQ answer.
        self.answer_sources: list[str] = []
        self.answerable = True
        self.calls = []  # (kind, system_prompt, messages)

    async def route(self, system, messages):
        self.calls.append(("route", system, list(messages)))
        result = self.routes.pop(0)  # IndexError = router called more often than expected
        if isinstance(result, Exception):
            raise result
        return result

    async def reply(self, system, messages):
        self.calls.append(("reply", system, list(messages)))
        if self.fail_replies:
            raise RuntimeError("stub reply failure")
        return f"reply {len(self.calls_of('reply'))}"

    async def answer(self, system, messages):
        self.calls.append(("answer", system, list(messages)))
        if self.fail_replies:
            raise RuntimeError("stub answer failure")
        n = len(self.calls_of("answer"))
        return RagAnswer(
            answer=f"answer {n}", sources=list(self.answer_sources), answerable=self.answerable
        )

    def calls_of(self, kind):
        return [c for c in self.calls if c[0] == kind]

    @property
    def last_reply_prompt(self):
        return self.calls_of("reply")[-1][1]

    @property
    def last_answer_prompt(self):
        return self.calls_of("answer")[-1][1]
