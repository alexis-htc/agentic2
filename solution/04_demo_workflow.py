"""
UDA-Hub End-to-End Demonstration Script
-----------------------------------------
Processes 5 diverse sample tickets through the complete workflow pipeline
and writes structured JSONL logs to logs/uda_hub.jsonl.

This script demonstrates:
- Ticket classification (category, urgency, complexity)
- Supervisor routing decisions (rule-based and LLM-based)
- Tool invocations (account_lookup, knowledge_search, refund_processing, subscription)
- Resolution with confidence scoring
- Escalation of critical/complex tickets
- Memory updates (long-term storage)

The resulting log file is a committed artifact that shows the full flow
without needing an API key to reproduce.

Usage:
    # Requires OPENAI_API_KEY in .env
    python 04_demo_workflow.py

    # View structured logs:
    cat logs/uda_hub.jsonl | python -m json.tool --no-ensure-ascii
    # Or with jq:
    cat logs/uda_hub.jsonl | jq .
"""

import os
import sys
import json

# Ensure solution/ is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from agentic.logging_config import setup_logging, reset_log_file, LOG_FILE
from utils import UDAHub


# ---------------------------------------------------------------------------
# Sample tickets covering multiple categories and outcomes
# ---------------------------------------------------------------------------

SAMPLE_TICKETS = [
    {
        "id": "DEMO-001",
        "customer_id": "1",
        "text": "I was charged twice for my premium subscription this month. I need a refund for the duplicate payment of $19.99.",
        "description": "Billing refund request - should trigger account_lookup + refund_processing tools, resolve with high confidence",
    },
    {
        "id": "DEMO-002",
        "customer_id": "2",
        "text": "The CultPass app keeps crashing when I try to view my booked events. I'm on Android 14 and the app version is 3.2.1.",
        "description": "Technical issue - should trigger knowledge_search, resolve with article-based guidance",
    },
    {
        "id": "DEMO-003",
        "customer_id": "3",
        "text": "I forgot my password and the reset email never arrives. I've checked my spam folder. My email is sarah@email.com.",
        "description": "Account access issue - should trigger knowledge_search + account_lookup",
    },
    {
        "id": "DEMO-004",
        "customer_id": "4",
        "text": "I am EXTREMELY upset! I booked VIP tickets for a concert last week and when I arrived they said my booking wasn't in the system. I paid $200 and now the event is over. This is UNACCEPTABLE and I want to speak to a manager immediately!",
        "description": "Critical escalation - high urgency, should route directly to escalation agent",
    },
    {
        "id": "DEMO-005",
        "customer_id": "5",
        "text": "I'd like to upgrade my subscription from basic to premium. What additional features will I get?",
        "description": "Subscription management - should trigger subscription_management + knowledge_search tools",
    },
]


def main():
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not found in .env file.")
        print("This demo requires an API key to run the full workflow.")
        print("Set OPENAI_API_KEY in your .env file and run again.")
        sys.exit(1)

    # Reset and initialize logging
    reset_log_file()
    setup_logging()

    print("=" * 70)
    print("  UDA-Hub End-to-End Demonstration")
    print("  Processing 5 sample tickets through the complete workflow")
    print("=" * 70)
    print(f"\nLogs will be written to: {LOG_FILE}\n")

    # Initialize UDA-Hub
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    hub = UDAHub(api_key=api_key, model_name=model_name, temperature=0.1)

    results = []

    for i, ticket in enumerate(SAMPLE_TICKETS, 1):
        print(f"\n{'─' * 70}")
        print(f"  Ticket {i}/5: {ticket['id']}")
        print(f"  Category: {ticket['description']}")
        print(f"  Customer: {ticket['customer_id']}")
        print(f"{'─' * 70}")
        print(f"  Input: {ticket['text'][:100]}...")

        # Start a fresh session for each ticket
        hub.start_session(customer_id=ticket["customer_id"])

        result = hub.process_ticket(
            ticket_text=ticket["text"],
            metadata={"ticket_id": ticket["id"]},
        )

        results.append({
            "ticket_id": ticket["id"],
            "customer_id": ticket["customer_id"],
            "input": ticket["text"],
            **result,
        })

        if result["success"]:
            print(f"\n  ✓ Outcome: {'ESCALATED' if result.get('escalated') else 'RESOLVED'}")
            if result.get("classification"):
                c = result["classification"]
                print(f"    Classification: {c['category']} | {c['urgency']} | {c['complexity']}")
            if result.get("tools_used"):
                print(f"    Tools used: {', '.join(result['tools_used'])}")
            print(f"    Agent flow: {' → '.join(result.get('actions_taken', []))}")
            print(f"    Response: {result['response'][:150]}...")
        else:
            print(f"\n  ✗ Error: {result.get('error', 'Unknown')}")

    # Print summary
    print(f"\n\n{'=' * 70}")
    print("  DEMONSTRATION SUMMARY")
    print(f"{'=' * 70}")

    resolved = sum(1 for r in results if r.get("success") and not r.get("escalated"))
    escalated = sum(1 for r in results if r.get("success") and r.get("escalated"))
    failed = sum(1 for r in results if not r.get("success"))

    print(f"\n  Total tickets: {len(results)}")
    print(f"  Resolved:      {resolved}")
    print(f"  Escalated:     {escalated}")
    print(f"  Failed:        {failed}")
    print(f"\n  Structured logs: {LOG_FILE}")
    print(f"  Log lines: {sum(1 for _ in open(LOG_FILE))}")
    print(f"\n  To inspect logs:")
    print(f"    cat {LOG_FILE} | jq .")
    print(f"    cat {LOG_FILE} | jq 'select(.agent == \"supervisor\")'")
    print(f"    cat {LOG_FILE} | jq 'select(.data.outcome == \"escalated\")'")
    print(f"\n{'=' * 70}\n")


if __name__ == "__main__":
    main()
