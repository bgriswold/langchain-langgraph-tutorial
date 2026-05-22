"""
LangChain Example: Multi-step summarization chain

Demonstrates the core LangChain pattern:
  PromptTemplate → LLM → OutputParser chained with the | operator

Three chained steps:
  1. Summarize the topic
  2. Generate a follow-up question from the summary
  3. Answer that follow-up question
"""

import sys
import warnings
from pathlib import Path

## Suppress a known Pydantic v1 compatibility warning with Python 3.14+.
## This comes from inside LangChain, not our code, so we silence it here.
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
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

## A single LLM instance reused across all three chains.
llm = ChatAnthropic(model="claude-haiku-4-5-20251001", api_key=api_key)

## StrOutputParser extracts the plain text content from the LLM's response
## object, so each chain returns a str rather than an AIMessage.
parser = StrOutputParser()


## ---------------------------------------------------------------------------
## Chains
##
## Each chain is built using the | (pipe) operator, which connects three steps:
##   ChatPromptTemplate  — formats the input dict into a list of messages
##   llm                 — sends those messages to the model and gets a response
##   parser              — extracts the plain text string from the response
##
## The result is a Runnable object with an .invoke(input_dict) method.
## Chains are composable: the output of one can be fed as input to the next.
## ---------------------------------------------------------------------------

## Chain 1: Produce a 2-3 sentence summary of the given topic.
summarize_chain = ChatPromptTemplate.from_messages([
    ("system", "You are a concise technical writer. Summarize the topic in 2-3 sentences."),
    ("human", "Topic: {topic}"),
]) | llm | parser

## Chain 2: Given a summary, generate one insightful follow-up question.
## The input key {summary} is populated with the output of summarize_chain.
question_chain = ChatPromptTemplate.from_messages([
    ("system", "You are a curious student. Given a summary, ask one insightful follow-up question. Ask only the question, no preamble."),
    ("human", "Summary: {summary}"),
]) | llm | parser

## Chain 3: Answer the follow-up question produced by question_chain.
## The input key {question} is populated with the output of question_chain.
answer_chain = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful technical expert. Answer the question clearly and concisely."),
    ("human", "Question: {question}"),
]) | llm | parser


def run(topic: str) -> None:
    """Run all three chains in sequence, passing each output into the next."""
    print(f"Topic: {topic}\n")

    ## Step 1: summarize the topic.
    summary = summarize_chain.invoke({"topic": topic})
    print(f"Summary:\n{summary}\n")

    ## Step 2: generate a follow-up question grounded in the summary.
    question = question_chain.invoke({"summary": summary})
    print(f"Follow-up question:\n{question}\n")

    ## Step 3: answer the follow-up question.
    answer = answer_chain.invoke({"question": question})
    print(f"Answer:\n{answer}\n")


if __name__ == "__main__":
    run("how retrieval-augmented generation (RAG) works")


## ---------------------------------------------------------------------------
## Exercise solutions
## ---------------------------------------------------------------------------

## Exercise 1 — Change the topic
## Call run() with any topic of your choice.

def exercise_1():
    run("how transformers work in deep learning")


## Exercise 2 — Add a fourth step
## Define a tldr_chain and extend run() to call it after the answer step.

tldr_chain = ChatPromptTemplate.from_messages([
    ("system", "Summarize the following in one sentence."),
    ("human", "{text}"),
]) | llm | parser


def run_with_tldr(topic: str) -> None:
    """Extended version of run() that adds a TL;DR step after the answer."""
    print(f"Topic: {topic}\n")

    summary = summarize_chain.invoke({"topic": topic})
    print(f"Summary:\n{summary}\n")

    question = question_chain.invoke({"summary": summary})
    print(f"Follow-up question:\n{question}\n")

    answer = answer_chain.invoke({"question": question})
    print(f"Answer:\n{answer}\n")

    ## Step 4: produce a one-sentence TL;DR of the answer.
    ## The input key is {text} to match the tldr_chain prompt template.
    tldr = tldr_chain.invoke({"text": answer})
    print(f"TL;DR:\n{tldr}\n")


def exercise_2():
    run_with_tldr("how retrieval-augmented generation (RAG) works")


## Exercise 3 — Change the persona
## Redefine question_chain with a different system persona and observe how
## the follow-up question changes in tone and focus.

skeptical_question_chain = ChatPromptTemplate.from_messages([
    ("system", "You are a skeptical scientist. Ask one probing follow-up question that challenges an assumption. Ask only the question, no preamble."),
    ("human", "Summary: {summary}"),
]) | llm | parser


def run_with_persona(topic: str) -> None:
    """Version of run() that uses the skeptical scientist persona for questions."""
    print(f"Topic: {topic}\n")

    summary = summarize_chain.invoke({"topic": topic})
    print(f"Summary:\n{summary}\n")

    ## Use the skeptical persona chain instead of the default question_chain.
    question = skeptical_question_chain.invoke({"summary": summary})
    print(f"Follow-up question (skeptical scientist):\n{question}\n")

    answer = answer_chain.invoke({"question": question})
    print(f"Answer:\n{answer}\n")


def exercise_3():
    run_with_persona("how retrieval-augmented generation (RAG) works")
