"""
LangGraph Example: Research assistant with conditional routing and cycles

Demonstrates the core LangGraph patterns:
  - Typed state shared across nodes
  - Nodes as plain functions
  - Conditional edges for branching logic
  - Cycles: the graph loops back to re-process follow-up questions

Graph structure:

  ┌─────────────────────────────────────────┐
  │                                         │
  ▼                                         │
assess ──► clarify ──► answer ──► followup ─┘
  │                      ▲
  └──────────────────────┘  (skips clarify if question is specific)
                         │
                       followup ──► END  (after max rounds)
"""

import sys
import warnings
from pathlib import Path

## Suppress a known Pydantic v1 compatibility warning with Python 3.14+.
## This comes from inside LangChain, not our code, so we silence it here.
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core")


def load_api_key() -> str:
    ## Read the API key directly from the .env file rather than relying on
    ## os.environ, which is sandboxed in the Claude Code environment.
    env_file = Path(__file__).parent.parent / ".env"
    for line in env_file.read_text().splitlines():
        if line.startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip()
    sys.exit("Error: ANTHROPIC_API_KEY not found in .env")


api_key = load_api_key()

from typing import TypedDict
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END

## A single LLM instance shared across all nodes in the graph.
llm = ChatAnthropic(model="claude-haiku-4-5-20251001", api_key=api_key)

## Controls how many question-answer rounds the graph runs before stopping.
## After MAX_ROUNDS answers, the followup node routes to END instead of looping.
MAX_ROUNDS = 2


## ---------------------------------------------------------------------------
## State
##
## LangGraph passes a single state dict between every node. Each node receives
## the current state and returns an updated copy — it never mutates in place.
## TypedDict gives us type hints for the keys without adding runtime overhead.
## ---------------------------------------------------------------------------

class ResearchState(TypedDict):
    question: str              ## The current question being answered (changes each round)
    needs_clarification: bool  ## Set by assess; read by the routing function
    clarification: str         ## Assumption made by the clarify node (empty if skipped)
    answer: str                ## The most recent answer; passed to followup for context
    round: int                 ## Tracks how many rounds have completed


## ---------------------------------------------------------------------------
## Nodes
##
## Each node is a plain Python function that takes the current state and returns
## an updated state. Using {**state, key: value} ensures we never accidentally
## drop fields — we spread the existing state and override only what changed.
## ---------------------------------------------------------------------------

def assess_question(state: ResearchState) -> ResearchState:
    """Ask the LLM whether the question needs clarification before answering."""
    print(f"\n  [round {state['round']}][node: assess] Question: {state['question']}")

    response = llm.invoke([
        HumanMessage(content=(
            f"Does this question need clarification to answer well? "
            f"Reply with only YES or NO.\n\nQuestion: {state['question']}"
        ))
    ])

    ## Parse the YES/NO reply into a boolean that the routing function will read.
    needs_clarification = "yes" in response.content.strip().lower()

    verdict = "needs clarification" if needs_clarification else "specific enough"
    print(f"  [round {state['round']}][node: assess] Result: {verdict}")

    ## Reset clarification each round so stale context from a previous round
    ## doesn't leak into this round's answer node.
    return {**state, "needs_clarification": needs_clarification, "clarification": ""}


def clarify(state: ResearchState) -> ResearchState:
    """Make a single clarifying assumption to improve the answer quality.

    This node is only reached when assess sets needs_clarification=True.
    The assumption it produces is stored in state and prepended to the
    prompt in the answer node.
    """
    print(f"  [round {state['round']}][node: clarify] Making a clarifying assumption...")

    response = llm.invoke([
        HumanMessage(content=(
            f"What one clarifying assumption should we make to best answer this question? "
            f"State it as a brief sentence.\n\nQuestion: {state['question']}"
        ))
    ])

    print(f"  [round {state['round']}][node: clarify] Assumption: {response.content.strip()}")
    return {**state, "clarification": response.content.strip()}


def answer(state: ResearchState) -> ResearchState:
    """Generate the answer, optionally prefixed with any clarifying assumption."""
    print(f"  [round {state['round']}][node: answer] Generating answer...")

    ## If the clarify node ran this round, prepend its assumption so the LLM
    ## knows what context it is answering under. Otherwise, ask directly.
    context = f"Assumption: {state['clarification']}\n\n" if state.get("clarification") else ""

    response = llm.invoke([
        HumanMessage(content=f"{context}Question: {state['question']}\n\nAnswer concisely.")
    ])

    print(f"\n  Answer: {response.content.strip()}\n")
    return {**state, "answer": response.content.strip()}


def generate_followup(state: ResearchState) -> ResearchState:
    """Generate a follow-up question and decide whether to loop or stop.

    This node sits between answer and the loop-back edge. It increments the
    round counter and generates a follow-up question grounded in the answer
    just produced. The routing function that follows reads the updated round
    counter to decide whether to loop back to assess or exit.
    """
    next_round = state["round"] + 1

    ## If we've hit the limit, skip generating a question — just bump the
    ## round counter so route_after_followup sees we're over the limit.
    if next_round > MAX_ROUNDS:
        return {**state, "round": next_round}

    print(f"  [round {state['round']}][node: followup] Generating follow-up question...")

    ## Ground the follow-up in the previous answer so each round builds on
    ## the last rather than starting from scratch.
    response = llm.invoke([
        HumanMessage(content=(
            f"Based on this answer, ask one specific follow-up question that digs deeper. "
            f"Ask only the question, no preamble.\n\n"
            f"Original question: {state['question']}\n"
            f"Answer: {state['answer']}"
        ))
    ])

    follow_up = response.content.strip()
    print(f"  [round {state['round']}][node: followup] Follow-up: {follow_up}")
    print(f"  [edge: conditional] Round {next_round} of {MAX_ROUNDS} — looping back to assess...")

    ## Replace question with the follow-up so the next assess node sees the
    ## new question, not the original one.
    return {**state, "question": follow_up, "round": next_round}


## ---------------------------------------------------------------------------
## Routing functions
##
## Routing functions are not nodes — they don't modify state. They read the
## current state and return the NAME of the next node to execute. LangGraph
## calls them automatically when add_conditional_edges is used.
## ---------------------------------------------------------------------------

def route_after_assessment(state: ResearchState) -> str:
    """Branch after assess: go to clarify if needed, otherwise skip to answer."""
    destination = "clarify" if state["needs_clarification"] else "answer"
    print(f"  [edge: conditional] Routing to → {destination}")
    return destination


def route_after_followup(state: ResearchState) -> str:
    """Branch after followup: loop back to assess, or exit the graph."""
    if state["round"] > MAX_ROUNDS:
        print("  [edge: conditional] Max rounds reached — ending.")
        return END  ## END is a LangGraph sentinel that terminates execution
    return "assess"


## ---------------------------------------------------------------------------
## Graph assembly
##
## StateGraph wires nodes and edges together into an executable graph.
## The graph is compiled once and can be invoked many times with different inputs.
## ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    graph = StateGraph(ResearchState)

    ## Register each node by name. The name is what routing functions return.
    graph.add_node("assess", assess_question)
    graph.add_node("clarify", clarify)
    graph.add_node("answer", answer)
    graph.add_node("followup", generate_followup)

    ## The entry point is the first node called when invoke() is run.
    graph.set_entry_point("assess")

    ## Conditional edge: after assess, call route_after_assessment to decide
    ## which node runs next (clarify or answer).
    graph.add_conditional_edges("assess", route_after_assessment)

    ## Fixed edges: clarify always goes to answer, answer always goes to followup.
    graph.add_edge("clarify", "answer")
    graph.add_edge("answer", "followup")

    ## Conditional edge: after followup, call route_after_followup to decide
    ## whether to loop back to assess or exit via END.
    graph.add_conditional_edges("followup", route_after_followup)

    ## compile() validates the graph structure and returns a runnable object.
    return graph.compile()


def run(question: str) -> None:
    app = build_graph()

    ## The initial state is passed to the entry node. Every field must be
    ## present because TypedDict does not allow missing keys at runtime.
    app.invoke({
        "question": question,
        "needs_clarification": False,
        "clarification": "",
        "answer": "",
        "round": 1,
    })


if __name__ == "__main__":
    separator = "=" * 60

    print(separator)
    print("Vague question — triggers clarify branch on round 1")
    print(separator)
    run("What is the best database?")

    print(separator)
    print("Specific question — skips clarify on all rounds")
    print(separator)
    run("Does PostgreSQL support full-text search natively?")


## ---------------------------------------------------------------------------
## Exercise solutions
## ---------------------------------------------------------------------------

## Exercise 1 — Increase MAX_ROUNDS
## Change MAX_ROUNDS to 3 and rebuild the graph to run an extra round.

def exercise_1():
    original = MAX_ROUNDS

    ## Temporarily patch MAX_ROUNDS at module level so all nodes see the change.
    import sys
    this = sys.modules[__name__]
    this.MAX_ROUNDS = 3

    run("What is the best database?")

    this.MAX_ROUNDS = original  ## Restore after the run.


## Exercise 2 — Add a summarize node
## Insert a new node between answer and followup that prints a one-sentence
## summary of the answer before generating the follow-up question.

def summarize_answer(state: ResearchState) -> ResearchState:
    """Print a one-sentence summary of the answer produced this round."""
    response = llm.invoke([
        HumanMessage(content=f"Summarize this in one sentence:\n\n{state['answer']}")
    ])
    print(f"  [node: summarize] {response.content.strip()}")
    return state  ## State is unchanged — this node only prints.


def build_graph_with_summarize() -> StateGraph:
    """Extended graph with a summarize node inserted after answer."""
    graph = StateGraph(ResearchState)

    graph.add_node("assess", assess_question)
    graph.add_node("clarify", clarify)
    graph.add_node("answer", answer)
    graph.add_node("summarize", summarize_answer)  ## New node
    graph.add_node("followup", generate_followup)

    graph.set_entry_point("assess")
    graph.add_conditional_edges("assess", route_after_assessment)
    graph.add_edge("clarify", "answer")
    graph.add_edge("answer", "summarize")           ## answer → summarize (was answer → followup)
    graph.add_edge("summarize", "followup")         ## summarize → followup
    graph.add_conditional_edges("followup", route_after_followup)

    return graph.compile()


def exercise_2():
    app = build_graph_with_summarize()
    app.invoke({
        "question": "What is the best database?",
        "needs_clarification": False,
        "clarification": "",
        "answer": "",
        "round": 1,
    })


## Exercise 3 — Confidence routing
## Add a confidence check after answer: if the answer seems uncertain,
## route to a refine node that asks for a more definitive response.

class ResearchStateWithConfidence(TypedDict):
    question: str
    needs_clarification: bool
    clarification: str
    answer: str
    round: int
    is_confident: bool  ## New field


def answer_with_confidence(state: ResearchStateWithConfidence) -> ResearchStateWithConfidence:
    """Generate answer and check whether it sounds confident or hedging."""
    print(f"  [round {state['round']}][node: answer] Generating answer...")
    context = f"Assumption: {state['clarification']}\n\n" if state.get("clarification") else ""
    response = llm.invoke([
        HumanMessage(content=f"{context}Question: {state['question']}\n\nAnswer concisely.")
    ])
    answer_text = response.content.strip()
    print(f"\n  Answer: {answer_text}\n")

    ## Flag the answer as uncertain if it contains common hedging phrases.
    hedging = any(word in answer_text.lower() for word in ["unclear", "depends", "it varies", "hard to say"])
    return {**state, "answer": answer_text, "is_confident": not hedging}


def refine(state: ResearchStateWithConfidence) -> ResearchStateWithConfidence:
    """Ask the LLM to give a more definitive answer when the first attempt hedged."""
    print(f"  [node: refine] Answer was uncertain — requesting a more definitive response...")
    response = llm.invoke([
        HumanMessage(content=(
            f"Your previous answer was too vague. Give a more definitive, opinionated answer.\n\n"
            f"Question: {state['question']}\nPrevious answer: {state['answer']}"
        ))
    ])
    refined = response.content.strip()
    print(f"\n  Refined answer: {refined}\n")
    return {**state, "answer": refined, "is_confident": True}


def route_after_answer(state: ResearchStateWithConfidence) -> str:
    """Route to refine if the answer was uncertain, otherwise continue to followup."""
    destination = "followup" if state["is_confident"] else "refine"
    print(f"  [edge: conditional] Answer confidence → routing to {destination}")
    return destination


def build_graph_with_confidence() -> StateGraph:
    graph = StateGraph(ResearchStateWithConfidence)

    graph.add_node("assess", assess_question)
    graph.add_node("clarify", clarify)
    graph.add_node("answer", answer_with_confidence)
    graph.add_node("refine", refine)
    graph.add_node("followup", generate_followup)

    graph.set_entry_point("assess")
    graph.add_conditional_edges("assess", route_after_assessment)
    graph.add_edge("clarify", "answer")
    graph.add_conditional_edges("answer", route_after_answer)  ## New conditional edge
    graph.add_edge("refine", "followup")                       ## refine always continues to followup
    graph.add_conditional_edges("followup", route_after_followup)

    return graph.compile()


def exercise_3():
    app = build_graph_with_confidence()
    app.invoke({
        "question": "What is the best database?",
        "needs_clarification": False,
        "clarification": "",
        "answer": "",
        "round": 1,
        "is_confident": True,
    })
