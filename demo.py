"""
Interactive CLI demo for the Agentic Marketing Command Center.

Usage:
    python demo.py                  # interactive REPL
    python demo.py --preset         # run preset demo queries automatically
"""

import os
import sys
import subprocess

# Auto-install missing dependencies using whichever Python is running this script
_REQUIRED = ["openai", "numpy", "scikit-learn", "fastapi", "uvicorn"]
for _pkg in _REQUIRED:
    try:
        __import__(_pkg.replace("-", "_"))
    except ImportError:
        print(f"Installing {_pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", _pkg, "--quiet"])

import uuid
import openai
import argparse
import textwrap
from marketing_command_center import (
    OrchestratorAgent, RAGPipeline, SEED_DOCS, MemoryStore, OPENAI_API_KEY
)

PRESET_QUERIES = [
    (
        "content",
        "Write a LinkedIn ad for our marketing analytics platform targeting CMOs. "
        "Include headline, body copy, and CTA. Tone should match our brand voice.",
    ),
    (
        "analytics",
        "Our LinkedIn CPL is $94 vs a $80 target. Q1 email CTR was 8.4%. "
        "Analyze performance gaps and recommend 3 specific actions to improve.",
    ),
    (
        "seo",
        "Identify our top keyword opportunities based on competitor gaps and "
        "give me a 30-day SEO quick-win plan.",
    ),
    (
        "multi-agent",
        "We're launching a new AI-powered attribution feature next month. "
        "Help me plan the launch: content for the campaign, expected KPIs to track, "
        "and SEO strategy to capture search demand.",
    ),
]

RESET   = "\033[0m"
BOLD    = "\033[1m"
CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
MAGENTA = "\033[95m"
DIM     = "\033[2m"

AGENT_COLORS = {
    "content":   GREEN,
    "analytics": YELLOW,
    "seo":       MAGENTA,
}


def print_banner():
    print(f"\n{BOLD}{CYAN}{'='*60}")
    print("   AGENTIC MARKETING COMMAND CENTER")
    print(f"   Powered by OpenAI {RESET}{CYAN}(gpt-4o){RESET}")
    print(f"{BOLD}{CYAN}{'='*60}{RESET}\n")
    print(f"{DIM}RAG knowledge base: {len(SEED_DOCS)} documents loaded{RESET}")
    print(f"{DIM}Agents: Orchestrator → Content | Analytics | SEO{RESET}\n")


def print_result(result: dict):
    routing = result["routing"]
    agents_invoked = [a["agent"] for a in routing.get("agents", [])]
    print(f"\n{BOLD}Routing:{RESET} {DIM}{routing.get('reasoning', '')}{RESET}")
    print(f"{BOLD}Agents invoked:{RESET} {', '.join(agents_invoked)}\n")

    if len(result["agent_outputs"]) > 1:
        for agent_name, output in result["agent_outputs"].items():
            color = AGENT_COLORS.get(agent_name, CYAN)
            print(f"{BOLD}{color}[{agent_name.upper()} AGENT]{RESET}")
            print(textwrap.fill(output, width=80, subsequent_indent="  "))
            print()
        print(f"{BOLD}{CYAN}{'─'*60}")
        print(f"SYNTHESIZED RESPONSE{RESET}")
        print(f"{BOLD}{CYAN}{'─'*60}{RESET}")

    print(result["synthesis"])
    print()


def run_preset(orchestrator: OrchestratorAgent, session_id: str):
    for label, query in PRESET_QUERIES:
        print(f"\n{BOLD}{CYAN}{'─'*60}{RESET}")
        print(f"{BOLD}[PRESET — {label.upper()}]{RESET}")
        print(f"{CYAN}Query:{RESET} {query}\n")
        input(f"{DIM}Press Enter to run...{RESET} ")
        result = orchestrator.run(session_id, query)
        print_result(result)


def run_interactive(orchestrator: OrchestratorAgent, session_id: str):
    print(f"{DIM}Type your marketing request. 'quit' to exit.{RESET}\n")
    while True:
        try:
            query = input(f"{BOLD}{CYAN}> {RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break
        result = orchestrator.run(session_id, query)
        print_result(result)


def main():
    parser = argparse.ArgumentParser(description="Marketing Command Center Demo")
    parser.add_argument("--preset", action="store_true", help="Run preset demo queries")
    args = parser.parse_args()

    api_key = OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("ERROR: Set the OPENAI_API_KEY environment variable first.")
        print("  Windows PowerShell: $env:OPENAI_API_KEY = 'sk-...'")
        sys.exit(1)

    client = openai.OpenAI(api_key=api_key)
    rag = RAGPipeline(top_k=3)
    rag.ingest(SEED_DOCS)
    memory = MemoryStore()
    orchestrator = OrchestratorAgent(client, rag, memory)
    session_id = str(uuid.uuid4())

    print_banner()

    if args.preset:
        run_preset(orchestrator, session_id)
    else:
        run_interactive(orchestrator, session_id)


if __name__ == "__main__":
    main()
