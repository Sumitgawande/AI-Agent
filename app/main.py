from contextlib import asynccontextmanager
from typing import AsyncIterator, TypedDict

from fastapi import FastAPI, Request
from fastmcp import FastMCP
from langgraph.graph import END, START, StateGraph
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from app.mcp_server import mcp
from app.graph import build_graph
from app.database import get_ito_group_secure_score


class AskRequest(BaseModel):
    question: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.graph = await build_graph()
        yield


app = FastAPI(title="FastAPI with Langgraph and FastMCP", lifespan=lifespan)


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "FastAPI with LangGraph and FastMCP is running"}

@app.post("/ask")
async def ask(request: AskRequest, http_request: Request) -> dict[str, str]:
    result = await http_request.app.state.graph.ainvoke(
        {"messages": [HumanMessage(content=request.question)]}
    )
    answer = result["messages"][-1].content
    return {"answer": answer if isinstance(answer, str)else str(answer)}


