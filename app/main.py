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
from pydantic import BaseModel, Field
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from app.graph import build_graph
from app.evaluation import judge_answer, record_judgment
from sqlalchemy.engine import make_url
import httpx
import psycopg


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

class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ConversationHistory(BaseModel):
    conversation_id: UUID
    messages: list[ConversationMessage]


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
        app.state.graph = await build_graph(checkpointer)
        yield


app = FastAPI(title="FastAPI with LangGraph and FastMCP", lifespan=lifespan)


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "FastAPI with LangGraph and FastMCP is running"}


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
            timeout=120,
        )

        answer_content = result["messages"][-1].content
        answer = (
            answer_content
            if isinstance(answer_content, str)
            else str(answer_content)
        )

        current_turn_messages = result["messages"][previous_message_count:]
        tool_results = [
            message.content
            if isinstance(message.content, str)
            else str(message.content)
            for message in current_turn_messages
            if isinstance(message, ToolMessage)
        ]
        judgment = await asyncio.wait_for(
            judge_answer(
                question=request.question,
                answer=answer,
                retrieved_contexts=result.get("retrieved_contexts", []),
                tool_results=tool_results,
            ),
            timeout=45,
        )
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
