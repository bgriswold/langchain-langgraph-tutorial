# LangChain & LangGraph Tutorial

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-Unlicense-blue)
![Lint](https://github.com/bgriswold/langchain-langgraph-tutorial/actions/workflows/lint.yml/badge.svg)

A hands-on, notebook-first introduction to building LLM-powered applications with **LangChain** and **LangGraph**, using Anthropic's Claude as the model backend.

Each module builds on the last — start at 01 and work forward, or jump to whichever topic you need.

---

## What is LangChain?

[LangChain](https://www.langchain.com) is a framework for composing LLM-powered applications from reusable building blocks. You connect prompt templates, models, and output parsers with the `|` pipe operator to form chains that transform an input all the way to a final output.

LangChain is best for **linear pipelines** where the path from input to output is fixed.

## What is LangGraph?

[LangGraph](https://langchain-ai.github.io/langgraph/) extends LangChain by letting you define workflows as **graphs** — with nodes (processing steps), edges (transitions), and a shared state that persists across every step. Crucially, LangGraph supports **conditional edges** and **cycles**, so the path through your application can vary at runtime and loop back to earlier steps.

LangGraph is best for **agents and multi-step reasoning** where the model's output determines what happens next.

## How do they compare?

| | LangChain | LangGraph |
|---|---|---|
| **Structure** | Linear chain | Directed graph |
| **Flow** | Fixed, top-to-bottom | Conditional, can loop |
| **State** | Passed manually between steps | Shared typed dict across all nodes |
| **Best for** | Pipelines, RAG | Agents, branching logic, cycles |

---

## Modules

### [01 — LangChain Basics](01_langchain_basics/)
Build your first chain. Learn prompt templates, the `|` pipe operator, output parsers, and how to sequence multiple steps.

### [02 — LangGraph Basics](02_langgraph_basics/)
Build your first graph. Learn typed state, node functions, conditional edges, and how to create cycles that loop back to earlier nodes.

### [03 — LangChain RAG Pipeline](03_langchain_rag/)
Build a complete retrieval-augmented generation pipeline: load a document, split it into chunks, embed the chunks, store them in a vector database, and answer questions grounded in the document.

### [04 — LangGraph Tool-Calling Agent](04_langgraph_agent/)
Build a ReAct agent that decides which tools to call (calculator, date lookup, knowledge base search), observes the results, and loops until it has a final answer.

---

## Prerequisites

- Python 3.10 or higher
- An [Anthropic API key](https://console.anthropic.com) (free tier available)

> **Note:** Modules 01–02 have no additional dependencies. Module 03 downloads an ~80 MB embedding model on first run. Module 04 requires no extra downloads.

---

## Setup

**1. Clone the repository**

```bash
git clone https://github.com/bgriswold/langchain-langgraph-tutorial.git
cd langchain-langgraph-tutorial
```

**2. Create a virtual environment** *(recommended)*

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Add your API key**

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder with your key from [console.anthropic.com](https://console.anthropic.com):

```
ANTHROPIC_API_KEY=sk-ant-...
```

**5. Launch Jupyter**

```bash
jupyter notebook
```

Then open the notebook for whichever module you want to start with.

---

## Running the solution scripts

Each module also includes a `solution.py` — a clean, commented Python script with the complete working solution. You can run any of them directly:

```bash
python3 01_langchain_basics/solution.py
python3 02_langgraph_basics/solution.py
python3 03_langchain_rag/solution.py
python3 04_langgraph_agent/solution.py
```

---

## Project structure

```
.
├── README.md
├── CONTRIBUTING.md
├── LICENSE
├── requirements.txt           # Pinned dependencies
├── .env.example               # API key template
├── .gitignore
├── .github/
│   └── workflows/
│       └── lint.yml           # Ruff linting on every push
├── 01_langchain_basics/
│   ├── notebook.ipynb         # Tutorial notebook with exercises
│   └── solution.py            # Complete working solution
├── 02_langgraph_basics/
│   ├── notebook.ipynb
│   └── solution.py
├── 03_langchain_rag/
│   ├── notebook.ipynb
│   ├── solution.py
│   └── sample_docs/
│       └── ai_systems.txt     # Sample document for the RAG pipeline
└── 04_langgraph_agent/
    ├── notebook.ipynb
    └── solution.py
```

---

## Troubleshooting

**`ANTHROPIC_API_KEY not found`**
Make sure `.env` exists in the repo root (not inside a module folder) and contains your key on its own line: `ANTHROPIC_API_KEY=sk-ant-...`

**`UserWarning: Core Pydantic V1 functionality isn't compatible with Python 3.14`**
This warning comes from inside LangChain, not your code. It is suppressed automatically in all notebooks and scripts. If you see it, it can be safely ignored — it does not affect functionality.

**`ModuleNotFoundError: No module named 'langchain_community'`**
You may be running outside your virtual environment, or the install was incomplete. Re-run:
```bash
pip install -r requirements.txt
```

**Module 03 hangs on first run**
The first run of `03_langchain_rag` downloads the `all-MiniLM-L6-v2` embedding model (~80 MB). This is a one-time download. Subsequent runs load the model from cache and start immediately.

**`faiss-cpu` fails to install**
`faiss-cpu` requires Python 3.12 or earlier on some platforms. If you are on Python 3.13+, try:
```bash
pip install faiss-cpu --pre
```
Or switch to a Python 3.11 virtual environment for module 03 only.

---

## Next steps

Once you have completed all four modules, here are natural directions to explore:

- **LangSmith** — Anthropic and LangChain's tracing and evaluation platform. Add two lines of code to get full visibility into every chain and graph run.
- **Streaming** — Both LangChain and LangGraph support token-by-token streaming so your UI can update as the model generates.
- **Persistence** — LangGraph supports checkpointing graph state to a database (SQLite, Postgres) so long-running agents can be paused and resumed.
- **Multi-agent systems** — Multiple LangGraph agents can collaborate, with one acting as a supervisor that routes tasks to specialized sub-agents.
- **Production RAG** — Replace the in-memory FAISS store with a hosted vector database like [Pinecone](https://www.pinecone.io) or [Weaviate](https://weaviate.io) for persistence and scale.

---

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is released into the public domain under [The Unlicense](LICENSE). Use it however you like, no attribution required.

---

## Resources

- [LangChain documentation](https://python.langchain.com)
- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [Anthropic API documentation](https://docs.anthropic.com)
- [LangSmith](https://smith.langchain.com)
