"""Interactive chat. Run: uv run --env-file .env python -m nodi_agent.cli"""

import argparse
import json
import sys

from nodi_agent.agent import build_agent


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Chat with the Nodi Bank support agent.")
    parser.add_argument("--simulate-primary-failure", action="store_true", help="skip the primary model")
    args = parser.parse_args(argv)
    try:
        agent = build_agent(args.simulate_primary_failure)
    except (RuntimeError, ValueError) as error:
        sys.exit(str(error))
    session = agent.new_session()
    print("Nodi Bank support. Type /quit or press Ctrl-D to exit.")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if message == "/quit":
            return
        if not message:
            continue
        reply = agent.handle(session, message)
        print(f"Agent: {reply.text}")
        if reply.handoff:
            print(json.dumps(reply.handoff, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
