"""
LangGraph Agent Example: Tool-calling agent with a reasoning loop

Demonstrates how LangGraph handles agents — systems where the LLM decides
what actions to take and the graph loops until the LLM signals it is done.

The agent has access to three tools:
  - calculate    — evaluate a mathematical expression
  - get_date     — return today's date
  - lookup_fact  — look up a fact from a small in-memory knowledge base

Graph structure:

  agent ──► tools ──► agent  (loop: LLM calls a tool, observes the result, decides next step)
  agent ──► END             (LLM signals it has a final answer — no more tool calls)
"""

import sys
import warnings
import math
from datetime import date
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core")


def load_api_key() -> str:
    """Read the API key from .env rather than os.environ, which is sandboxed in Claude Code."""
    env_file = Path(__file__).parent.parent / ".env"
    for line in env_file.read_text().splitlines():
        if line.startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip()
    sys.exit("Error: ANTHROPIC_API_KEY not found in .env")


api_key = load_api_key()

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing import Annotated
from typing_extensions import TypedDict


## ---------------------------------------------------------------------------
## Tools
##
## A tool is a Python function decorated with @tool. LangGraph (and the LLM)
## can see the function name, docstring, and argument types — so write them
## clearly. The LLM uses these to decide when and how to call each tool.
## ---------------------------------------------------------------------------

KNOWLEDGE_BASE = {
    "langchain": "LangChain is a framework for building LLM-powered applications using composable chains.",
    "langgraph": "LangGraph is a library for building stateful, graph-based LLM workflows with cycles and conditional routing.",
    "rag": "Retrieval-augmented generation (RAG) enhances LLMs by retrieving relevant documents before generating an answer.",
    "faiss": "FAISS (Facebook AI Similarity Search) is an in-memory vector store used for fast nearest-neighbor search.",
    "embeddings": "Embeddings are dense numerical vectors that represent text semantically — similar texts have similar vectors.",
}


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Supports standard arithmetic operators (+, -, *, /), exponentiation (**),
    and math functions like sqrt(), log(), sin(), cos(), pi, and e.

    Examples: '2 + 2', 'sqrt(144)', '2 ** 10', 'pi * 5 ** 2'
    """
    try:
        ## Allow only safe math operations — no builtins, just math module.
        result = eval(expression, {"__builtins__": {}}, vars(math))  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Error evaluating '{expression}': {exc}"


@tool
def get_date() -> str:
    """Return today's date in YYYY-MM-DD format."""
    return date.today().isoformat()


@tool
def lookup_fact(topic: str) -> str:
    """Look up a fact about an AI/ML topic from the knowledge base.

    Available topics: langchain, langgraph, rag, faiss, embeddings.
    Returns a one-sentence description, or a not-found message.
    """
    result = KNOWLEDGE_BASE.get(topic.lower().strip())
    if result:
        return result
    available = ", ".join(KNOWLEDGE_BASE.keys())
    return f"Topic '{topic}' not found. Available topics: {available}"


## ---------------------------------------------------------------------------
## State
##
## MessagesState (via add_messages) is the standard state for agent graphs.
## add_messages is an Annotated reducer: instead of replacing the messages list
## on each node return, it appends the new messages to the existing list.
## This is how the agent maintains its conversation history across the loop.
## ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


## ---------------------------------------------------------------------------
## Nodes
## ---------------------------------------------------------------------------

tools = [calculate, get_date, lookup_fact]

llm = ChatAnthropic(model="claude-haiku-4-5-20251001", api_key=api_key)

## bind_tools tells the LLM about our tools so it can choose to call them.
llm_with_tools = llm.bind_tools(tools)


def agent_node(state: AgentState) -> AgentState:
    """Call the LLM with the current message history.

    The LLM either returns a final answer (plain text) or a tool call
    (structured request to invoke one of the bound tools).
    """
    response = llm_with_tools.invoke(state["messages"])
    ## Returning {"messages": [response]} appends the new message to history
    ## because of the add_messages reducer on AgentState.
    return {"messages": [response]}


## ToolNode is a prebuilt node that executes whatever tool calls the LLM requested
## and appends the tool results back into the message history.
tool_node = ToolNode(tools)


## ---------------------------------------------------------------------------
## Routing
##
## tools_condition is a prebuilt routing function. It reads the last message:
##   - If it contains tool calls → return "tools" (run the tool node)
##   - If it does not           → return END (the agent is done)
## ---------------------------------------------------------------------------

## ---------------------------------------------------------------------------
## Graph assembly
## ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")

    ## After the agent node, use tools_condition to decide: call a tool or finish.
    graph.add_conditional_edges("agent", tools_condition)

    ## After tools run, always go back to the agent so it can reason about the result.
    graph.add_edge("tools", "agent")

    return graph.compile()


def run(question: str) -> None:
    """Run the agent on a question and print the final answer."""
    app = build_graph()
    print(f"\nQuestion: {question}")

    ## Pass the question as a HumanMessage to start the conversation.
    result = app.invoke({"messages": [HumanMessage(content=question)]})

    ## The last message in history is the agent's final answer.
    print(f"Answer: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    run("What is 15% of 847, rounded to the nearest whole number?")
    run("What is today's date, and how many days until the end of 2025?")
    run("What is LangGraph, and how does it relate to RAG?")
    run("What is the square root of the area of a circle with radius 7? Use pi.")


## ---------------------------------------------------------------------------
## Exercise solutions
## ---------------------------------------------------------------------------

## Exercise 1 — Add a new tool
## Define a word_count tool and register it alongside the existing ones.

@tool
def word_count(text: str) -> str:
    """Count the number of words in a string and return the result."""
    count = len(text.split())
    return f"{count} words"


def exercise_1():
    extended_tools = [calculate, get_date, lookup_fact, word_count]
    extended_llm = llm.bind_tools(extended_tools)

    def extended_agent_node(state: AgentState) -> AgentState:
        response = extended_llm.invoke(state["messages"])
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", extended_agent_node)
    graph.add_node("tools", ToolNode(extended_tools))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    app = graph.compile()

    result = app.invoke({"messages": [HumanMessage(
        content="How many words are in the phrase 'the quick brown fox jumps over the lazy dog'?"
    )]})
    print(f"A: {result['messages'][-1].content}\n")


## Exercise 2 — Expand the knowledge base
## Add new entries to KNOWLEDGE_BASE and ask a multi-lookup question.

EXTENDED_KNOWLEDGE_BASE = {
    **KNOWLEDGE_BASE,
    "prompt engineering": "Prompt engineering is the practice of designing inputs to LLMs to elicit better, more reliable outputs.",
    "fine-tuning": "Fine-tuning is the process of further training a pre-trained model on a smaller, domain-specific dataset to improve performance on a target task.",
    "langsmith": "LangSmith is an observability platform for tracing, debugging, and evaluating LangChain and LangGraph applications.",
}


@tool
def lookup_extended_fact(topic: str) -> str:
    """Look up a fact about an AI/ML topic from the extended knowledge base.

    Available topics: langchain, langgraph, rag, faiss, embeddings,
    prompt engineering, fine-tuning, langsmith.
    """
    result = EXTENDED_KNOWLEDGE_BASE.get(topic.lower().strip())
    if result:
        return result
    available = ", ".join(EXTENDED_KNOWLEDGE_BASE.keys())
    return f"Topic '{topic}' not found. Available topics: {available}"


def exercise_2():
    extended_tools = [calculate, get_date, lookup_extended_fact]
    extended_llm = llm.bind_tools(extended_tools)

    def extended_agent_node(state: AgentState) -> AgentState:
        response = extended_llm.invoke(state["messages"])
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", extended_agent_node)
    graph.add_node("tools", ToolNode(extended_tools))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    app = graph.compile()

    result = app.invoke({"messages": [HumanMessage(
        content="What is LangSmith, and how does prompt engineering relate to fine-tuning?"
    )]})
    print(f"A: {result['messages'][-1].content}\n")


## Exercise 3 — Limit the number of tool calls
## Add a tool_calls counter to state and exit with an error if it exceeds 5.

MAX_TOOL_CALLS = 5


class GuardedAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    tool_calls: int  ## Incremented each time the tools node runs


def guarded_agent_node(state: GuardedAgentState) -> GuardedAgentState:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response], "tool_calls": state["tool_calls"]}


def guarded_tool_node_fn(state: GuardedAgentState) -> GuardedAgentState:
    """Run tools and increment the counter."""
    result = tool_node.invoke(state)
    return {**result, "tool_calls": state["tool_calls"] + 1}


def route_with_guard(state: GuardedAgentState) -> str:
    """Route to tools, END normally, or END with a warning if over the limit."""
    if state["tool_calls"] >= MAX_TOOL_CALLS:
        ## Append an error message and exit rather than looping forever.
        print(f"  [guard] Max tool calls ({MAX_TOOL_CALLS}) reached — stopping.")
        return END
    return tools_condition(state)


def exercise_3():
    graph = StateGraph(GuardedAgentState)
    graph.add_node("agent", guarded_agent_node)
    graph.add_node("tools", guarded_tool_node_fn)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", route_with_guard)
    graph.add_edge("tools", "agent")
    app = graph.compile()

    result = app.invoke({
        "messages": [HumanMessage(content="What is 2+2?")],
        "tool_calls": 0,
    })
    print(f"A: {result['messages'][-1].content}\n")
