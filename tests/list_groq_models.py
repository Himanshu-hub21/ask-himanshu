
import os

from groq import Groq
from dotenv import load_dotenv

load_dotenv()


def main():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing from .env"
        )

    client = Groq(
        api_key=api_key,
        timeout=30.0,
        max_retries=2
    )

    models = client.models.list()

    print("=" * 70)
    print("AVAILABLE GROQ MODELS")
    print("=" * 70)

    for model in sorted(
        models.data,
        key=lambda item: item.id
    ):

        print(f"\nModel: {model.id}")

        print(
            "  Active:",
            getattr(model, "active", "Unknown")
        )

        print(
            "  Context window:",
            getattr(
                model,
                "context_window",
                "Unknown"
            )
        )

        print(
            "  Maximum completion tokens:",
            getattr(
                model,
                "max_completion_tokens",
                "Unknown"
            )
        )

    print("\n" + "=" * 70)
    print(f"Total models: {len(models.data)}")
    print("[PASS] Groq API connectivity")
    print("=" * 70)


if __name__ == "__main__":
    main()
