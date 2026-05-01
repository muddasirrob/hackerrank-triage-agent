#!/usr/bin/env python3
"""
Main entry point for the Multi-Domain Support Triage Agent.

Reads support tickets from CSV, processes each through the triage pipeline,
and writes results to output.csv.

Usage:
    python main.py                          # Process support_tickets.csv
    python main.py --sample                 # Process sample_support_tickets.csv (for testing)
    python main.py --rebuild                # Force rebuild of the vector index
    python main.py --verbose                # Show detailed processing info
    python main.py --single "issue text"    # Process a single ticket interactively
"""

import argparse
import csv
import sys
import time
from pathlib import Path

# Ensure code/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import INPUT_CSV, SAMPLE_CSV, OUTPUT_CSV, OPENAI_API_KEY, GEMINI_API_KEY, N8N_WEBHOOK_URL, LLM_PROVIDER
from retriever import CorpusRetriever
from agent import TriageAgent


def read_tickets(csv_path: Path) -> list:
    """Read support tickets from a CSV file."""
    tickets = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tickets.append({
                "issue": row.get("Issue", row.get("issue", "")).strip(),
                "subject": row.get("Subject", row.get("subject", "")).strip(),
                "company": row.get("Company", row.get("company", "")).strip(),
            })
    return tickets


def write_results(results: list, output_path: Path):
    """Write triage results to CSV."""
    fieldnames = [
        "issue", "subject", "company",
        "response", "product_area", "status",
        "request_type", "justification",
    ]

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def process_single(agent: TriageAgent, issue: str, subject: str = "", company: str = "None"):
    """Process a single ticket interactively."""
    print(f"\n{'='*70}")
    print(f"  Issue: {issue}")
    print(f"  Subject: {subject}")
    print(f"  Company: {company}")
    print(f"{'='*70}")

    result = agent.process_ticket(issue, subject, company)

    print(f"\n  Status: {result['status']}")
    print(f"  Product Area: {result['product_area']}")
    print(f"  Request Type: {result['request_type']}")
    print(f"  Response: {result['response']}")
    print(f"  Justification: {result['justification']}")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Domain Support Triage Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    Process all support tickets
  python main.py --sample           Run on sample tickets (with expected output)
  python main.py --rebuild          Force rebuild vector index
  python main.py --verbose          Show detailed processing
  python main.py --single "My card was stolen"
        """
    )
    parser.add_argument("--sample", action="store_true", help="Use sample tickets instead of main set")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild the vector index")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--single", type=str, help="Process a single issue interactively")
    parser.add_argument("--subject", type=str, default="", help="Subject for --single mode")
    parser.add_argument("--company", type=str, default="None", help="Company for --single mode")
    args = parser.parse_args()

    # ── Validate API key ────────────────────────────────────────────────
    if not OPENAI_API_KEY and not GEMINI_API_KEY and not N8N_WEBHOOK_URL:
        print("ERROR: No LLM API key or Webhook found.")
        print("Set one of these environment variables:")
        print("  set OPENAI_API_KEY=your_key_here")
        print("  set GEMINI_API_KEY=your_key_here")
        print("  set N8N_WEBHOOK_URL=your_webhook_url")
        print("Or create a .env file in the project root.")
        sys.exit(1)

    # ── Banner ──────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  Multi-Domain Support Triage Agent")
    print("  HackerRank Orchestrate Hackathon (May 2026)")
    print("=" * 70)
    print()

    # ── Initialize ──────────────────────────────────────────────────────
    print("[1/3] Initializing vector store...")
    start = time.time()
    retriever = CorpusRetriever(force_rebuild=args.rebuild)
    print(f"  Done in {time.time() - start:.1f}s")

    print("\n[2/3] Initializing triage agent...")
    agent = TriageAgent(retriever, verbose=args.verbose)
    print("  Done")

    # ── Single mode ─────────────────────────────────────────────────────
    if args.single:
        print("\n[3/3] Processing single ticket...")
        process_single(agent, args.single, args.subject, args.company)
        return

    # ── Batch mode ──────────────────────────────────────────────────────
    csv_path = SAMPLE_CSV if args.sample else INPUT_CSV
    print(f"\n[3/3] Processing tickets from: {csv_path.name}")

    tickets = read_tickets(csv_path)
    print(f"  Found {len(tickets)} tickets to process\n")

    results = []
    for i, ticket in enumerate(tickets, 1):
        print(f"  [{i}/{len(tickets)}] Processing: {ticket['issue'][:60]}...")

        start = time.time()
        output = None
        retries = 3
        while retries > 0:
            try:
                output = agent.process_ticket(
                    issue=ticket["issue"],
                    subject=ticket["subject"],
                    company_field=ticket["company"],
                )
                break
            except Exception as e:
                retries -= 1
                if "429" in str(e) and retries > 0:
                    wait = 2 ** (3 - retries)
                    print(f"    [WARN] Rate limit hit. Retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                print(f"    [ERROR] {e}")
                output = {
                    "status": "escalated",
                    "product_area": "general_support",
                    "response": "An error occurred processing this ticket. A human agent will assist you.",
                    "justification": f"Processing error: {str(e)}",
                    "request_type": "product_issue",
                }
                break

        elapsed = time.time() - start
        print(f"    -> {output['status']} | {output['request_type']} | {output['product_area']} ({elapsed:.1f}s)")

        results.append({
            "issue": ticket["issue"],
            "subject": ticket["subject"],
            "company": ticket["company"],
            "response": output["response"],
            "product_area": output["product_area"],
            "status": output["status"].capitalize() if output["status"] == "replied" else output["status"].capitalize(),
            "request_type": output["request_type"],
            "justification": output["justification"],
        })

        # Add a delay to respect Gemini's 15 RPM free tier limit
        if i < len(tickets):
            time.sleep(4.1)

    # ── Write output ────────────────────────────────────────────────────
    output_path = OUTPUT_CSV
    write_results(results, output_path)

    print(f"\n{'='*70}")
    print(f"  Results written to: {output_path}")
    print(f"  Total tickets: {len(results)}")

    # Summary stats
    replied = sum(1 for r in results if r["status"].lower() == "replied")
    escalated = sum(1 for r in results if r["status"].lower() == "escalated")
    print(f"  Replied: {replied} | Escalated: {escalated}")

    type_counts = {}
    for r in results:
        t = r["request_type"]
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"  Request types: {type_counts}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
