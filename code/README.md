# Multi-Domain Support Triage Agent

This directory contains the source code for the AI Support Triage Agent, built for the HackerRank Orchestrate Hackathon.

## Overview

The agent triages support tickets for HackerRank, Claude, and Visa by utilizing a Retrieval-Augmented Generation (RAG) architecture. It pre-classifies tickets for high-risk situations, retrieves relevant context from a local knowledge base using ChromaDB, and leverages an LLM (Gemini or OpenAI via n8n) to generate a grounded, structured JSON response.

## Architecture & Workflow

1.  **Data Ingestion (`corpus_loader.py`)**: Crawls the `data/` directory and creates markdown chunk embeddings using ChromaDB's ONNX model.
2.  **Pre-Classification (`classifier.py`)**: Applies deterministic regex and keyword mapping to detect company domain, urgency, and high-risk flags (e.g., fraud, stolen items, outages).
3.  **RAG Retrieval (`retriever.py`)**: Performs similarity searches on the local database to pull the 5 most relevant corpus chunks.
4.  **Agent Orchestration (`agent.py`)**: Assembles a system prompt enforcing safety constraints and calls the LLM, then securely parses the output into the required fields.
5.  **Execution (`main.py`)**: Reads the input CSV, controls iteration, and outputs predictions.

## Setup & Requirements

1. Ensure the required Python packages are installed (see project root `requirements.txt` if provided):
   ```bash
   pip install chromadb openai google-generativeai python-dotenv requests
   ```
2. Create a `.env` file in the project root with your configuration:
   ```env
   # Auto-detected. Choose one of the following:
   OPENAI_API_KEY=your_key_here
   GEMINI_API_KEY=your_key_here
   N8N_WEBHOOK_URL=your_webhook_url  # Used to route OpenAI calls via an n8n webhook
   ```

## Running the Code

From within the `code/` directory, run:

```bash
# Process the main support tickets and output to support_tickets/output.csv
python main.py

# Process sample tickets (useful for testing)
python main.py --sample

# Rebuild the ChromaDB vector index from the data/ directory
python main.py --rebuild

# Test a single query interactively
python main.py --single "My card was stolen" --company "Visa"
```

## Features for Evaluability

*   **Deterministic Fallbacks**: Hard-coded safety overrides for unparseable LLM output.
*   **Rate Limit Handlers**: Built-in exponential backoff for APIs (e.g., handling 429s).
*   **No Environment Pollution**: Database is stored cleanly inside `code/.chroma_db`.
