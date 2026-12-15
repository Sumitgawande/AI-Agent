from contextlib import asynccontextmanager
from typing import AsyncIterator, TypedDict

from fastapi import FastAPI
from fastmcp import FastMCP
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel


mcp = FastMCP(title="FastAPI MCP Server")


@mcp.tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b


class GraphState(TypedDict):
    message: str
    response: str


class GraphRequest(BaseModel):
    message: str


def process_message(state: GraphState) -> dict[str, str]:
    return { "response": f"Received: {state['message']}" }    


workflow = StateGraph(GraphState)
workflow.add_node("process_message", process_message)
workflow.add_edge(START, "process_message")
workflow.add_edge("process_message", END)
graph = workflow.compile()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="FastAPI with Langgraph and FastMCP", lifespan=lifespan)
app.mount("/mcp", mcp.http_app(path="/"))

@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "FastAPI with LangGraph and FastMCP is running"}

@app.post("/run")
def run_graph(request: GraphRequest) -> dict[str, str]:
    return graph.invoke({"message": request.message})


