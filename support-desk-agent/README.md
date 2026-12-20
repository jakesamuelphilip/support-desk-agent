# Support Desk Agent

A free AI customer-support agent that runs entirely on your own computer. No account, no API key, no cloud.

- **Model:** [Ollama](https://ollama.com) (local LLM)
- **Knowledge:** RAG over the `policies/` folder (text files, plus an image read with OCR)
- **Tools:** `search_policy`, `get_order`, `issue_refund`
- **Guardrails:** refund rules are enforced in code, and a human manager approves refunds over $200
- **Memory:** the conversation is remembered between messages

## Project files

| File | What it does |
|---|---|
| `agent.py` | The agent loop and chat interface |
| `rag.py` | Reads documents (text and OCR), chunks them, embeds them, searches by meaning |
| `tools.py` | The tools and the guardrails that live in code |
| `mcp_server.py` | Optional: the same tools as an MCP server |
| `setup_sample_data.py` | Creates the sample `policies/` folder |
| `requirements.txt` | Python dependencies |

## Setup

### 1. Install Ollama and download the models

Install Ollama from <https://ollama.com>, make sure it is running, then:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### 2. Install Tesseract (needed to read the warranty image)

- **Windows:** install the UB Mannheim build of Tesseract
- **Mac:** `brew install tesseract`
- **Linux:** `sudo apt install tesseract-ocr`

Without Tesseract the agent still runs, but it skips the image and cannot answer warranty questions.

### 3. Install the Python packages

Python 3.9 or newer is recommended.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Mac / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Create the sample policy documents

```bash
python setup_sample_data.py
```

This creates a `policies/` folder with a refund policy, a shipping policy, and a warranty policy saved as a picture. You can add your own `.txt`, `.md`, `.png` or `.jpg` files to that folder.

## Run it

Interactive chat:

```bash
python agent.py
```

Scripted demo (runs a set of example questions):

```bash
python agent.py --demo
```

Things to try:

- `What is the refund policy?`
- `How long is the warranty on electronics?`
- `Where is order 4824?`
- `Refund order 4821, it is damaged`
- `Order 4822, the monitor arrived damaged. Please refund it.` (asks the manager for approval, because it is over $200)

Chat commands: `/reset` clears the conversation, `/quit` exits.

## Configuration

Set these environment variables to change defaults:

| Variable | Default | Purpose |
|---|---|---|
| `CHAT_MODEL` | `llama3.2:3b` | The Ollama chat model |
| `EMBED_MODEL` | `nomic-embed-text` | The Ollama embedding model |
| `OLLAMA_URL` | `http://localhost:11434` | Where Ollama is running |

Example: `CHAT_MODEL=llama3.1:8b python agent.py`

## How the guardrails work

The model can never approve a large refund. In `tools.py`, the `approved` flag is not part of the tool schema, unknown arguments are stripped, and only the human approval step in `agent.py` can set it. Refund rules (reason, 30-day window, delivered status, amount limits, no double refunds) are checked in code, whatever the model decides.

## Optional: MCP server

Expose the same tools to any MCP-compatible app:

```bash
pip install mcp
npx @modelcontextprotocol/inspector python mcp_server.py
```

The MCP server refuses refunds over $200, because it has no human in the loop.

## Troubleshooting

- **"Cannot reach Ollama":** start the Ollama app or run `ollama serve`.
- **"model not found":** run the `ollama pull` commands in step 1.
- **"The 'policies' folder was not found":** run `python setup_sample_data.py`.
- **Warranty questions are not answered:** Tesseract is probably not installed or not on your PATH.
