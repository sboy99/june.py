"""`TurnContextStore` that keeps the newest contexts in process memory."""

from collections import OrderedDict

from june.runtime.domain import TurnContext

MAX_CONTEXTS = 1000


class InMemoryTurnContextStore:
    def __init__(self, max_contexts: int = MAX_CONTEXTS) -> None:
        self._max = max_contexts
        self._contexts: OrderedDict[tuple[str, str], TurnContext] = OrderedDict()

    def put(self, session_id: str, context: TurnContext) -> None:
        key = (session_id, context.turn_id)
        self._contexts[key] = context
        self._contexts.move_to_end(key)
        while len(self._contexts) > self._max:
            self._contexts.popitem(last=False)

    def get(self, session_id: str, turn_id: str) -> TurnContext | None:
        return self._contexts.get((session_id, turn_id))
