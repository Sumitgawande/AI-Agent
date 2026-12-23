import os
from typing import Annotated, TypedDict
from pathlib import Path
from pathlib import Path
from dotenv import load_dotenv
from langchain.mcp import MCPAdapter
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableConfig
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableConfig
from app.mcp_server import mcp
from time import perf_counter
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import asyncio

import httpx

from app.database import get_ito_group_secure_score as fetch_ito_score

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "faiss_index"
MCP_URL = "http://127.0.0.1:8001/mcp"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    retrieved_contexts: list[str]
    llm_ttft_ms: float
    retrieved_contexts: list[str]
    llm_ttft_ms: float


async def build_graph(checkpointer: AsyncPostgresSaver):
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    if not INDEX_DIR.is_dir():
        raise RuntimeError(
            f"FAISS index directory not found: {INDEX_DIR}. "
            "Run the metadata ingestion script to create it."
        )

    vector_store = FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 4}) 
     
    async def load_mcp_tools():
        async with MCPAdapter(MCP_URL) as adapter:
            return await adapter.list_tools()

    for attempt in range(3):
        try:
            tools = await asyncio.wait_for(load_mcp_tools(), timeout=15)
            break
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            raise RuntimeError("MCP tool discovery timed out") from exc
        except httpx.NetworkError as exc:
            if attempt == 2:
                raise RuntimeError(
                        "MCP server unavailable after 3 attempts"
                ) from exc
            await asyncio.sleep(0.5 * (2 ** attempt))

    if not tools:
        raise ValueError("The MCP server did not provide any tool")


    llm = ChatOllama(
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        temperature=0
    ).bind_tools(tools)


    async def call_llm(state: AgentState, config: RunnableConfig) -> dict[str, object]:
        response = None
        user_message = next(
            (
                message
                for message in reversed(state["messages"])
                if isinstance(message, HumanMessage)
            ),
            None,
        )

        if user_message is None:
            raise ValueError("No user message found in graph state")


        question = str(user_message.content)
        documents = await retriever.ainvoke(question, config=config)
        context_documents = [document.page_content for document in documents]
        context = "\n\n".join(context_documents)

        if not context:
            context = "No relevant schema metadata was retrieved."
    
        
        system_message = SystemMessage(
            content=(
                "Use the retrieved schema metadata to understand database "
                "tables and columns. Its business descriptions may be inferred, "
                "not verified. Use MCP tools for current database values. "
                "Do not invent values; if no available tool can answer, say so."
                f"\n\nRetrieved schema context:\n{context}"
            )
        )   

        for attempt in range(3):
            started_at = perf_counter()
            response = None
            ttft_ms = None

            async def collect_response():
                nonlocal response, ttft_ms

                async for chunk in llm.astream(
                    [system_message, *state["messages"]],
                    config=config,
                ):
                    response = chunk if response is None else response + chunk
                    if ttft_ms is None:
                        ttft_ms = (perf_counter() - started_at) * 1000

            try:
                await asyncio.wait_for(collect_response(), timeout=35)
                if response is None:
                    raise RuntimeError("Ollama returned no response chunks")
                break
            except (
                httpx.NetworkError,
                httpx.TimeoutException,
                asyncio.TimeoutError,
            ):
                if attempt == 2:
                    raise
                await asyncio.sleep(0.5 * (2 ** attempt))

        return {"messages": [response],
                "retrieved_contexts": context_documents, "llm_ttft_ms": ttft_ms,}


    workflow = StateGraph(AgentState)
    workflow.add_node("llm", call_llm)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_edge(START, "llm")
    workflow.add_conditional_edges("llm", tools_condition)
    workflow.add_edge("tools", "llm")

    return workflow.compile(checkpointer=checkpointer)