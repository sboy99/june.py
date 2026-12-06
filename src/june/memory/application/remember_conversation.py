"""Use case that summarizes a transcript and stores the summary as a pending Episode."""

from collections.abc import Sequence

from june.memory.application.remember import RememberEpisode
from june.memory.domain import Episode
from june.memory.ports import Summarizer, TranscriptTurn
from june.shared import DomainError
from june.shared.helpers import require_text


class RememberConversation:
    """Summarize transcript turns and store the summary as a pending episode."""

    def __init__(self, summarizer: Summarizer, remember_episode: RememberEpisode) -> None:
        self._summarizer = summarizer
        self._remember_episode = remember_episode

    async def execute(
        self, user_id: str, turns: Sequence[TranscriptTurn], *, session_id: str
    ) -> Episode:
        require_text(user_id, "user id")
        require_text(session_id, "session id")
        if not turns:
            raise DomainError("a conversation needs at least one turn")
        summary = await self._summarizer.summarize(turns)
        return await self._remember_episode.execute(user_id, summary, session_id=session_id)
