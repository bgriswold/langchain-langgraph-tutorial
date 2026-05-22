"""
LangChain RAG Example: Question answering over a local document

Demonstrates the full retrieval-augmented generation (RAG) pipeline:
  1. Load  — read a text document from disk
  2. Split — break it into overlapping chunks
  3. Embed — convert each chunk to a vector using a local embedding model
  4. Store  — index the vectors in an in-memory FAISS vector store
  5. Retrieve — find chunks most similar to the user's question
  6. Generate — pass the retrieved chunks + question to Claude for an answer
"""

import sys
import warnings
from pathlib import Path

## Suppress a known Pydantic v1 compatibility warning with Python 3.14+.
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
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

## ---------------------------------------------------------------------------
## Step 1: Load
## ---------------------------------------------------------------------------

## TextLoader reads a plain text file and wraps it in a Document object.
## Document has two fields: page_content (the text) and metadata (source path, etc.).
doc_path = Path(__file__).parent / "sample_docs" / "ai_systems.txt"
loader = TextLoader(str(doc_path))
documents = loader.load()

## ---------------------------------------------------------------------------
## Step 2: Split
## ---------------------------------------------------------------------------

## LLMs have a context window limit, so we split the document into smaller chunks.
## RecursiveCharacterTextSplitter tries to split on paragraph breaks first (\n\n),
## then sentence breaks (\n), then characters — to keep chunks semantically coherent.
## chunk_overlap ensures context is not lost at chunk boundaries.
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks.")

## ---------------------------------------------------------------------------
## Step 3: Embed
## ---------------------------------------------------------------------------

## Embeddings convert text into dense numerical vectors. Two pieces of text with
## similar meanings will have embeddings that are close together in vector space.
## all-MiniLM-L6-v2 is a small, fast, free model that runs locally — no API key needed.
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

## ---------------------------------------------------------------------------
## Step 4: Store
## ---------------------------------------------------------------------------

## FAISS (Facebook AI Similarity Search) is an in-memory vector store.
## from_documents() embeds each chunk and indexes the vectors for fast similarity search.
vector_store = FAISS.from_documents(chunks, embeddings)
print("Vector store built.")

## ---------------------------------------------------------------------------
## Step 5: Retrieve
## ---------------------------------------------------------------------------

## A retriever wraps the vector store and exposes a .invoke(query) interface.
## k=3 means: return the 3 most similar chunks to each query.
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

## ---------------------------------------------------------------------------
## Step 6: Generate — the RAG chain
## ---------------------------------------------------------------------------

## The prompt instructs the LLM to answer only from the provided context,
## which prevents it from hallucinating facts not present in the document.
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a helpful assistant. Answer the question using only the context below. "
        "If the answer is not in the context, say so.\n\n"
        "Context:\n{context}"
    )),
    ("human", "{question}"),
])

llm = ChatAnthropic(model="claude-haiku-4-5-20251001", api_key=api_key)


def format_docs(docs) -> str:
    """Join retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


## RunnablePassthrough passes the input through unchanged so the chain receives
## both {context} (from the retriever) and {question} (the original query).
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)


def ask(question: str) -> None:
    """Run the RAG chain and print the answer."""
    print(f"\nQ: {question}")
    answer = rag_chain.invoke(question)
    print(f"A: {answer}\n")


if __name__ == "__main__":
    ask("What is retrieval-augmented generation?")
    ask("What is FAISS and what is it used for?")
    ask("What are the three stages of the RAG pipeline?")
    ask("Who invented the transformer architecture?")  ## Not in the document — tests grounding


## ---------------------------------------------------------------------------
## Exercise solutions
## ---------------------------------------------------------------------------

## Exercise 1 — Use your own document
## Swap out the source file and rebuild the vector store. Everything else
## (splitting, embedding, retrieval, generation) stays exactly the same.

def exercise_1(file_path: str, question: str) -> None:
    """Load a different document and answer a question about it."""
    from langchain_community.document_loaders import TextLoader

    custom_docs = TextLoader(file_path).load()
    custom_chunks = splitter.split_documents(custom_docs)
    custom_store = FAISS.from_documents(custom_chunks, embeddings)
    custom_retriever = custom_store.as_retriever(search_kwargs={"k": 3})

    custom_chain = (
        {"context": custom_retriever | format_docs, "question": RunnablePassthrough()}
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    print(f"Q: {question}")
    print(f"A: {custom_chain.invoke(question)}\n")


## Exercise 2 — Tune chunk size
## Rebuild the vector store with different chunk sizes and compare retrieval.
## Smaller chunks are more precise; larger chunks preserve more context.

def exercise_2(question: str = "What are the three stages of the RAG pipeline?") -> None:
    """Compare retrieval with chunk_size=200 vs chunk_size=1000."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    for size in [200, 1000]:
        small_splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=50)
        small_chunks = small_splitter.split_documents(documents)
        small_store = FAISS.from_documents(small_chunks, embeddings)
        small_retriever = small_store.as_retriever(search_kwargs={"k": 3})

        chain = (
            {"context": small_retriever | format_docs, "question": RunnablePassthrough()}
            | rag_prompt
            | llm
            | StrOutputParser()
        )

        print(f"--- chunk_size={size} ({len(small_chunks)} chunks) ---")
        print(f"Q: {question}")
        print(f"A: {chain.invoke(question)}\n")


## Exercise 3 — Show your sources
## Print the retrieved chunks alongside the answer so the reader can see
## exactly which parts of the document informed the response.

def ask_with_sources(question: str) -> None:
    """Run the RAG chain and print both the answer and the source chunks."""
    print(f"Q: {question}\n")

    ## Retrieve chunks separately so we can display them.
    retrieved_chunks = retriever.invoke(question)

    print("Sources:")
    for i, chunk in enumerate(retrieved_chunks, 1):
        print(f"  [{i}] {chunk.page_content[:150].strip()}...")
    print()

    answer = rag_chain.invoke(question)
    print(f"A: {answer}\n")


def exercise_3():
    ask_with_sources("What is FAISS and what is it used for?")
