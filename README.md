# Multi-Domain Support Triage Agent

This repository contains an AI Support Triage Agent developed for the **HackerRank Orchestrate Hackathon (May 2026)**.

The agent is designed to automatically process incoming support tickets across three major product ecosystems:
- **HackerRank Support**
- **Claude Help Center**
- **Visa Support**

## How It Works

The agent acts as a highly intelligent first line of defense using a **Retrieval-Augmented Generation (RAG)** architecture. For every incoming ticket, it:

1. **Pre-Classifies the Ticket**: Uses deterministic logic to identify the company domain and flag any high-risk situations (e.g., fraud, security vulnerabilities, lawsuits).
2. **Retrieves Official Documentation**: Searches a local ChromaDB vector database (built from the official support corpus) to find the top 5 most relevant articles.
3. **Generates Grounded Responses**: Passes the context to an LLM to decide whether the ticket can be safely replied to or if it requires human escalation. 
4. **Enforces Safety Constraints**: If a ticket is high-risk, or if the retrieved documentation doesn't contain the answer, the agent gracefully escalates the issue, ensuring no hallucinatory policies are made up.

## Architecture Highlights

*   **Custom LLM Routing (n8n)**: To bypass rate limits and scale effectively, the agent securely routes OpenAI completions through a custom n8n webhook.
*   **Fully Local Vector Store**: Uses ChromaDB's ONNX embeddings to keep data retrieval entirely local and fast without external dependencies.
*   **Strict JSON Output**: The LLM output is heavily constrained and parsed cleanly to output deterministic predictions (`replied` vs `escalated`, `product_area`, etc.).

## Setup & Quickstart

1. Install the required dependencies:
   ```bash
   pip install chromadb openai google-generativeai python-dotenv requests
   ```

2. Set your environment variables (or create a `.env` file):
   ```env
   N8N_WEBHOOK_URL=your_n8n_openai_webhook_url
   # Or alternatively use direct API keys:
   # OPENAI_API_KEY=your_key
   # GEMINI_API_KEY=your_key
   ```

3. Run the processing script:
   ```bash
   cd code
   python main.py
   ```

This will read all tickets from `support_tickets.csv`, process them through the agent, and generate a final `output.csv` with predictions.