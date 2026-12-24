import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator, Literal
from dotenv import load_dotenv
from uuid import UUID, uuid4
from fastapi import FastAPI, Request, HTTPException
from langfuse.langchain import CallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from pydantic import BaseModel, Field, ValidationError
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from app.graph import build_graph
from app.evaluation import (
    StructuredAssistantAnswer,
    judge_answer,
    record_judgment,
)
from sqlalchemy.engine import make_url
import httpx
import psycopg
import json
from fastapi.responses import StreamingResponse
from langgraph.types import Command


load_dotenv()
logger = logging.getLogger(__name__)

class AskRequest(BaseModel):
    question: str
    conversation_id: UUID = Field(default_factory=uuid4)


class AskResponse(BaseModel):
    answer: str
    ttft: float
    judge_score: float
    judge_reasoning: str
    conversation_id: UUID = Field(default_factory=uuid4)
    evidence_status: Literal["supported", "insufficient"]

class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ConversationHistory(BaseModel):
    conversation_id: UUID
    messages: list[ConversationMessage]


class ConversationSummary(BaseModel):
    conversation_id: UUID
    title: str
    updated_at: str


class ToolApprovalRequest(BaseModel):
    approved: bool



@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    database_url = (
        os.getenv("CHECKPOINT_DATABASE_URL")
        or os.getenv("DATABASE_URL")
    )
    if not database_url:
        raise RuntimeError(
            "Set CHECKPOINT_DATABASE_URL or DATABASE_URL in the project .env"
        )
    url = make_url(database_url)
    if url.get_backend_name() != "postgresql":
            raise RuntimeError("LangGraph checkpointing requires PostgreSQL")

    url = url.update_query_dict({"connect_timeout": "5"})
    checkpoint_dsn = url.set(drivername="postgresql").render_as_string(
        hide_password=False
    )

    async with AsyncPostgresSaver.from_conn_string(checkpoint_dsn) as checkpointer:
        try:
            await asyncio.wait_for(checkpointer.setup(), timeout=20)
        except asyncio.TimeoutError as exc:
            raise RuntimeError(
                "PostgreSQL checkpoint setup timed out after 20 seconds"
            ) from exc
        app.state.checkpointer = checkpointer
        app.state.graph = await build_graph(checkpointer)
        yield


app = FastAPI(title="FastAPI with LangGraph and FastMCP", lifespan=lifespan)


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "FastAPI with LangGraph and FastMCP is running"}


@app.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(http_request: Request) -> list[ConversationSummary]:
    checkpointer = http_request.app.state.checkpointer
    conversations: dict[str, ConversationSummary] = {}

    try:
        async for checkpoint in checkpointer.alist(None, limit=1000):
            configurable = checkpoint.config.get("configurable", {})
            thread_id = configurable.get("thread_id")
            if not thread_id or thread_id in conversations:
                continue

            values = checkpoint.checkpoint.get("channel_values", {})
            messages = values.get("messages", [])
            first_question = next(
                (
                    str(message.content).strip()
                    for message in messages
                    if isinstance(message, HumanMessage)
                    and str(message.content).strip()
                ),
                None,
            )
            if not first_question:
                continue

            try:
                conversation_id = UUID(str(thread_id))
            except ValueError:
                logger.warning("Skipping checkpoint with non-UUID thread_id %r", thread_id)
                continue

            checkpoint_timestamp = checkpoint.checkpoint.get("ts")
            conversations[thread_id] = ConversationSummary(
                conversation_id=conversation_id,
                title=first_question[:42],
                updated_at=(
                    str(checkpoint_timestamp)
                    if checkpoint_timestamp
                    else ""
                ),
            )
    except psycopg.OperationalError as exc:
        logger.exception("PostgreSQL is unavailable while listing conversations")
        raise HTTPException(
            status_code=503,
            detail="Conversation storage is unavailable. Try again shortly.",
        ) from exc

    return list(conversations.values())


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest, http_request: Request) -> AskResponse:
    graph = http_request.app.state.graph
    thread_config = {
        "configurable": {"thread_id": str(request.conversation_id)}
    }

    callback_handler = CallbackHandler()
    try:
        prior_state = await asyncio.wait_for(
            graph.aget_state(thread_config),
            timeout=10,
        )
        previous_message_count = len(prior_state.values.get("messages", []))

        result = await asyncio.wait_for(
            graph.ainvoke(
                {"messages": [HumanMessage(content=request.question)]},
                config={
                    **thread_config,
                    "callbacks": [callback_handler],
                    "run_name": "rag-question-answer",
                    "metadata": {
                        "conversation_id": str(request.conversation_id),
                    },
                },
            ),
            timeout=600,
        )

        structured_answer = StructuredAssistantAnswer.model_validate(
            result.get("structured_answer")
        )
        answer = structured_answer.answer

        current_turn_messages = result["messages"][previous_message_count:]
        tool_results = [
            message.content
            if isinstance(message.content, str)
            else str(message.content)
            for message in current_turn_messages
            if isinstance(message, ToolMessage)
        ]

        retrieved_contexts = result.get("retrieved_contexts", [])
        judgment = await asyncio.wait_for(
            judge_answer(
                question=request.question,
                answer=answer,
                retrieved_contexts=retrieved_contexts,
                tool_results=tool_results,
            ),
            timeout=600,
        )
    except ValidationError as exc:
        logger.exception("The model response did not match its schema")
        raise HTTPException(
            status_code=502,
            detail="The model returned a response that did not match the required schema.",
        ) from exc
    except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
        logger.warning("A dependency timed out while processing /ask", exc_info=exc)
        raise HTTPException(
            status_code=504,
            detail="The request timed out while waiting for a dependency.",
        ) from exc
    except (httpx.NetworkError, psycopg.OperationalError) as exc:
        logger.exception("A required dependency is unavailable while processing /ask")
        raise HTTPException(
            status_code=503,
            detail="A required service is unavailable. Try again shortly.",
        ) from exc

    trace_id = callback_handler.last_trace_id
    if not trace_id:
        raise RuntimeError("Langfuse did not provide a trace ID for this request")
    record_judgment(trace_id, judgment)

    return AskResponse(
        answer=answer,
        ttft=float(result["llm_ttft_ms"]),
        judge_score=judgment.score,
        judge_reasoning=judgment.reasoning,
        conversation_id=request.conversation_id,
        evidence_status=structured_answer.evidence_status,
    )


@app.get("/conversations/{conversation_id}",
         response_model=ConversationHistory)
async def get_conversation(
    conversation_id: UUID,
    http_request:Request
) -> ConversationHistory:
    config = {"configurable": {"thread_id": str(conversation_id)}}
    try:
        snapshot = await asyncio.wait_for(
            http_request.app.state.graph.aget_state(config),
            timeout=10,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Timed out while loading conversation history.",
        ) from exc
    except psycopg.OperationalError as exc:
        logger.exception("PostgreSQL is unavailable while loading conversation history")
        raise HTTPException(
            status_code=503,
            detail="Conversation storage is unavailable. Try again shortly.",
        ) from exc
    saved_messages = snapshot.values.get("messages", [])

    if not saved_messages:
        raise HTTPException(status_code=404, detail="Conversation not found")

    history = []
    for message in saved_messages:
        if isinstance(message, HumanMessage):
            history.append(
                ConversationMessage(role="user", content=str(message.content))
            )
        elif isinstance(message, AIMessage) and not message.tool_calls:
            if message.content:
                history.append(
                    ConversationMessage(
                        role="assistant",
                        content=(
                            message.content
                            if isinstance(message.content, str)
                            else str(message.content)
                        ),
                    )
                )

    return ConversationHistory(
        conversation_id=conversation_id,
        messages=history,
    )


@app.post("/ask/stream")
async def ask_stream(
    request: AskRequest,
    http_request: Request,
) -> StreamingResponse:
    graph = http_request.app.state.graph
    thread_config = {
        "configurable": {"thread_id": str(request.conversation_id)}
    }

    callback_handler = CallbackHandler()

    async def events() -> AsyncIterator[str]:
        def send_event(event: dict) -> str:
            return json.dumps(event, ensure_ascii=False) + "\n"

        try:
            yield send_event({
                "type": "progress",
                "message": "Preparing your question..."
            })

            prior_state = await asyncio.wait_for(
                graph.aget_state(thread_config),
                timeout=10,
            )

            previous_message_count = len(
                prior_state.values.get("messages", [])
            )

            

            result = await asyncio.wait_for(
                graph.ainvoke(
                    {"messages": [HumanMessage(content=request.question)]},
                    config={
                        **thread_config,
                        "callbacks": [callback_handler],
                        "run_name": "rag-question-answer",
                        "metadata": {
                            "conversation_id": str(request.conversation_id),
                        },
                    },
                ),
                timeout=600,
            )

            interrupts = result.get("__interrupt__", ())
            if interrupts:
                yield send_event({
                    "type": "approval_required",
                    "approval": interrupts[0].value,
                })
                return

            structured_answer = StructuredAssistantAnswer.model_validate(
                result.get("structured_answer")
            )
            answer = structured_answer.answer
            current_turn_messages = result["messages"][previous_message_count:]
            tool_results = [
                message.content
                if isinstance(message.content, str)
                else str(message.content)
                for message in current_turn_messages
                if isinstance(message, ToolMessage)
            ]
            retrieved_contexts = result.get("retrieved_contexts", [])
            yield send_event({
                "type": "progress",
                "message": "Checking the answer against the available evidence...",
            })

            judgment = await asyncio.wait_for(
                judge_answer(
                    question=request.question,
                    answer=answer,
                    retrieved_contexts=retrieved_contexts,
                    tool_results=tool_results,
                ),
                timeout=600,
            )

            trace_id = callback_handler.last_trace_id
            if not trace_id:
                raise RuntimeError("Langfuse did not provide a trace ID")
            record_judgment(trace_id, judgment)

            yield send_event({
                "type": "done",
                "answer": structured_answer.answer,
                "evidence_status": structured_answer.evidence_status,
                "ttft": float(result["llm_ttft_ms"]),
                "judge_score": judgment.score,
                "judge_reasoning": judgment.reasoning,
                "conversation_id": str(request.conversation_id),
            })

        except ValidationError as exc:
            logger.exception("The model response did not match its schema")
            yield send_event({
                "type": "error",
                "detail": "The model returned a response that did not match the required schema.",
            })
        except RuntimeError as exc:
            logger.exception("The model did not return a structured response")
            yield send_event({
                "type": "error",
                "detail": "The model did not return a valid structured response.",
            })
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            logger.warning(
                "A dependency timed out during streamed /ask",
                exc_info=exc,
            )
            yield send_event({
                "type": "error",
                "detail": "The request timed out while waiting for a dependency.",
            })
        except (httpx.NetworkError, psycopg.OperationalError) as exc:
            logger.exception("A required service failed during streamed /ask")
            yield send_event({
                "type": "error",
                "detail": "A required service is unavailable. Try again shortly.",
            })

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/conversations/{conversation_id}/approval")
async def resume_after_approval(
    conversation_id: UUID,
    request: ToolApprovalRequest,
    http_request: Request,
) -> dict[str, object]:
    graph = http_request.app.state.graph
    config = {"configurable": {"thread_id": str(conversation_id)}}

    snapshot = await graph.aget_state(config)
    pending_interrupts = [
        interrupt
        for task in snapshot.tasks
        for interrupt in task.interrupts
    ]

    if not pending_interrupts:
        raise HTTPException(
            status_code=409,
            detail="This conversation has no pending approval request.",
        )

    result = await graph.ainvoke(
        Command(resume={"approved": request.approved}),
        config=config,
    )    

    interrupts = result.get("__interrupt__", ())
    if interrupts:
        return {
            "status": "approval_required",
            "approval": interrupts[0].value,
        }

    structured_answer = StructuredAssistantAnswer.model_validate(
        result.get("structured_answer")
    )
    return {
        "status": "completed",
        "answer": structured_answer.answer,
        "evidence_status": structured_answer.evidence_status,
        "conversation_id": str(conversation_id),
    }    

