from __future__ import annotations

import argparse
import json

from rich.console import Console

from .config import load_environment
from .graph import run_agent
from .retrieval import RetrievalIndex
from .schemas import CoachState, UserMemory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the League macro coach agent.")
    parser.add_argument("--question", default=None, help="User question to answer. Omit to start interactive mode.")
    parser.add_argument("--case-id", default=None, help="Optional labelled screenshot case id.")
    parser.add_argument(
        "--variant",
        default="final",
        choices=["plain", "caption_only", "hybrid", "no_verifier", "final"],
        help="System variant to run.",
    )
    parser.add_argument("--memory-json", default=None, help="Optional JSON user memory.")
    args = parser.parse_args()

    load_environment()
    memory = UserMemory()
    if args.memory_json:
        memory = UserMemory.model_validate(json.loads(args.memory_json))

    console = Console()
    index = RetrievalIndex()

    if not args.question:
        run_chat_loop(console=console, index=index, variant=args.variant, memory=memory, case_id=args.case_id)
        return

    state = CoachState(
        question=args.question,
        case_id=args.case_id,
        variant=args.variant,
        memory=memory,
    )
    result = run_agent(state, index)
    console.print(result.final_answer)


def run_chat_loop(
    *,
    console: Console,
    index: RetrievalIndex,
    variant: str,
    memory: UserMemory,
    case_id: str | None = None,
) -> None:
    console.print("\nLeague Macro Coach ready. Type 'exit' to quit.")
    console.print("Commands: /case case_001, /case none, /memory, /memory {\"preferred_style\":\"low-risk\"}\n")

    active_case_id = case_id

    while True:
        prompt = "You"
        if active_case_id:
            prompt += f" [{active_case_id}]"
        user = input(f"{prompt}: ").strip()

        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue

        if user.startswith("/case"):
            parts = user.split(maxsplit=1)
            if len(parts) == 1 or parts[1].lower() in {"none", "clear", "off"}:
                active_case_id = None
                console.print("Active case cleared.\n")
            else:
                requested_case = parts[1].strip()
                if index.get_case(requested_case):
                    active_case_id = requested_case
                    console.print(f"Active case set to {active_case_id}.\n")
                else:
                    console.print(f"Unknown case id: {requested_case}\n")
            continue

        if user.startswith("/memory"):
            parts = user.split(maxsplit=1)
            if len(parts) == 1:
                console.print(memory.model_dump_json(indent=2) + "\n")
            else:
                try:
                    updated = memory.model_dump()
                    updated.update(json.loads(parts[1]))
                    memory = UserMemory.model_validate(updated)
                    console.print("Memory updated.\n")
                except json.JSONDecodeError as exc:
                    console.print(f"Invalid JSON: {exc}\n")
            continue

        state = CoachState(
            question=user,
            case_id=active_case_id,
            variant=variant,
            memory=memory,
        )
        result = run_agent(state, index)
        console.print(f"\nAgent: {result.final_answer}\n")


if __name__ == "__main__":
    main()
