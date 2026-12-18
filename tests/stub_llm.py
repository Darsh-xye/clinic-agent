"""A fake LLM for tests: no network, no key, same answer every run.

Each test says what the router should decide. Replies are numbered ("reply 1",
"reply 2", ...), and every call is recorded so tests can check what the LLM was told.
"""

from clinic_agent.llm import RouteDecision


class StubLLM:
    def __init__(self, *routes):
        """StubLLM(("faq", "hinglish"), ("book", "en")): the router decides faq/hinglish
        on the 1st turn and book/en on the 2nd. Pass an exception to make that turn fail."""
        self.routes = [
            RouteDecision(intent=r[0], lang=r[1]) if isinstance(r, tuple) else r for r in routes
        ]
        self.fail_replies = False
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

    def calls_of(self, kind):
        return [c for c in self.calls if c[0] == kind]

    @property
    def last_reply_prompt(self):
        return self.calls_of("reply")[-1][1]
