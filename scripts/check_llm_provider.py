"""Check provider behavior offline, or use --live with approved synthetic data."""

import argparse
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

from app.infrastructure.llm.providers.openai_provider import (
    EmptyLLMResponseError,
    OpenAIProvider,
)

SYSTEM = "Answer only from the supplied maintenance instruction. Be brief."
QUESTION = (
    "Instruction: For fault E1045, contact the maintenance supervisor. "
    "Question: Who should I contact for E1045?"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    if args.live:
        provider = OpenAIProvider.from_settings()
    else:
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Contact the maintenance supervisor."
                    )
                )
            ]
        )
        provider = OpenAIProvider(client, "offline-stub")

    started = perf_counter()
    answer = provider.generate(SYSTEM, QUESTION)
    elapsed_ms = (perf_counter() - started) * 1000
    supported = "maintenance supervisor" in answer.lower()
    print(f"model={provider.model} elapsed_ms={elapsed_ms:.1f} supported={supported}")
    print(f"answer={answer}")
    if not supported:
        raise SystemExit("Answer missed the expected maintenance role")

    if not args.live:
        client.chat.completions.create.assert_called_once_with(
            model="offline-stub",
            max_completion_tokens=512,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": QUESTION},
            ],
        )
        client.chat.completions.create.return_value = SimpleNamespace(choices=[])
        try:
            provider.generate(SYSTEM, QUESTION)
        except EmptyLLMResponseError:
            print("empty_response=rejected")
        else:
            raise SystemExit("Empty provider output was accepted")


if __name__ == "__main__":
    main()
