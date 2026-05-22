# Contributing

Thank you for your interest in improving this tutorial. Contributions of all kinds are welcome — typo fixes, clearer explanations, additional exercises, and new examples.

## How to contribute

1. **Fork the repository** and create a branch from `main`.
2. **Make your changes.** See the guidelines below.
3. **Open a pull request** with a clear description of what you changed and why.

## Guidelines

### Keeping the tutorial approachable

This repo targets beginners and intermediate developers who are new to LangChain or LangGraph. When adding or editing content, prefer clarity over cleverness. Assume the reader has Python experience but has not used these libraries before.

### Notebook conventions

- Every code cell should be runnable in isolation after the setup cells at the top of the notebook have been run.
- Markdown cells should explain the *why* before showing the *how*.
- Exercises belong at the end of each notebook in their own section. Include a clear problem statement and a `# Your code here` placeholder.
- Do not commit notebooks with cell outputs included — clear all outputs before committing (`Kernel → Restart & Clear Output` in Jupyter).

### Code style

This project uses `ruff` for linting. Before submitting, run:

```bash
ruff check .
```

Fix any reported issues, or add an inline `# noqa: <code>` comment if suppression is intentional.

### Adding a new example

If you're adding a new numbered example folder (e.g. `05_something/`), follow the existing pattern:

- `notebook.ipynb` — the tutorial notebook with prose, code, and exercises
- `solution.py` — a clean, commented `.py` version of the final solution

Update `README.md` to include the new folder in the project structure and the "Running the examples" section.

## Reporting issues

If you find a bug, a broken instruction, or an outdated dependency, please [open an issue](../../issues). Include your Python version, operating system, and the full error message.
