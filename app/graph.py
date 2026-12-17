import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter
from langchain_core.messages import AnyMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.mcp_server import mcp

from app.database import get_ito_group_secure_score as fetch_ito_score

load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


async def build_graph():
    async with MCPAdapter("http://127.0.0.1:8001/mcp") as adapter:
        tools = await adapter.list_tools()

    if not tools:
        raise ValueError("The MCP server did not provide any tool")


    llm = ChatOllama(
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        temperature=0
    ).bind_tools(tools)


    async def call_llm(state: AgentState) -> dict[str, list[AnyMessage]]:
        system_message = SystemMessage(
            content=(
                "Answer accurately. Use the ITO secure-score MCP tool for "
                "questions about the ITO group secure score. Do not invent values."
            )
        )   
        response = await llm.ainvoke([system_message, *state["messages"]])
        return {"messages": [response]}


    workflow = StateGraph(AgentState)
    workflow.add_node("llm", call_llm)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_edge(START, "llm")
    workflow.add_conditional_edges("llm", tools_condition)
    workflow.add_edge("tools", "llm")

    return workflow.compile()   