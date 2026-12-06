"""Scheduler wiring for the agent builder: the Job runner and its scheduled Chat service."""

from june.agent_tooling import build_agent_loop
from june.config import Settings
from june.llm import ChatModel
from june.runtime import ChatService, ToolRunner
from june.scheduling import JobRunner, JobStore, ReflectionPort, RunStore, SessionDeleter
from june.shared import Clock, IdGenerator


def scheduled_chat(
    chat_service: ChatService, chat_model: ChatModel, tools: ToolRunner, settings: Settings
) -> ChatService:
    """The Chat service running its turns on a loop under the scheduled Budget."""
    return chat_service.with_agent_loop(
        build_agent_loop(chat_model, tools, settings, settings.scheduled_budget)
    )


def build_job_runner(
    *,
    chat_service: ChatService,
    chat_model: ChatModel,
    tools: ToolRunner,
    reflection: ReflectionPort,
    sessions: SessionDeleter,
    job_store: JobStore,
    run_store: RunStore,
    settings: Settings,
    clock: Clock,
    ids: IdGenerator,
) -> JobRunner:
    """The Job runner, chatting through the Chat service with a loop under the scheduled Budget."""
    return JobRunner(
        chat=scheduled_chat(chat_service, chat_model, tools, settings),
        reflection=reflection,
        sessions=sessions,
        jobs=job_store,
        runs=run_store,
        clock=clock,
        ids=ids,
        config=settings.scheduler_config,
    )
