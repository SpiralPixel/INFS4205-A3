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
    parser.add_argument("--image-path", default=None, help="Optional uploaded/local screenshot path.")
    parser.add_argument(
        "--variant",
        default="final",
        choices=["plain", "caption_only", "caption+image_embeddings", "final"],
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
        run_chat_loop(console=console, index=index, variant=args.variant, memory=memory, image_path=args.image_path)
        return

    state = CoachState(
        question=args.question,
        image_path=args.image_path,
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
    image_path: str | None = None,
) -> None:
    console.print("\nLeague Macro Coach ready. Type 'exit' to quit.")
    console.print("Commands: /image path/to/screenshot.png, /image none, /memory\n")

    active_image_path = image_path

    while True:
        prompt = "You"
        if active_image_path:
            prompt += " [image]"
        user = input(f"{prompt}: ").strip()

        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue

        if user.startswith("/image"):
            parts = user.split(maxsplit=1)
            if len(parts) == 1 or parts[1].lower() in {"none", "clear", "off"}:
                active_image_path = None
                console.print("Active image cleared.\n")
            else:
                active_image_path = parts[1].strip()
                console.print(f"Active image set to {active_image_path}.\n")
            continue

        if user.startswith("/memory"):
            console.print(memory.model_dump_json(indent=2) + "\n")
            continue

        state = CoachState(
            question=user,
            image_path=active_image_path,
            variant=variant,
            memory=memory,
        )
        result = run_agent(state, index)
        memory.recent_queries.append(user)
        memory.recent_queries = memory.recent_queries[-6:]
        console.print(f"\nAgent: {result.final_answer}\n")


if __name__ == "__main__":
    main()
