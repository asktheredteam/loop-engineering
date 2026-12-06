import argparse
import json
import os
import time
from pathlib import Path

import dspy

from presets import PRESETS


def load_dotenv():
    env_file = Path(__file__).with_name(".env")
    if not env_file.is_file():
        return

    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        name, separator, value = line.partition("=")
        if separator and name.strip() == "GEMINI_API_KEY":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if not os.environ.get("GEMINI_API_KEY", "").strip():
                os.environ["GEMINI_API_KEY"] = value


def main():
    parser = argparse.ArgumentParser(description="DSPy Multi-Domain Prompt Factory")
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        required=True,
        help="Domain preset to optimize",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=6,
        help="Number of MIPROv2 optimization trials (default: 6)",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key.startswith("AIza"):
        raise ValueError(
            "GEMINI_API_KEY must be a Google AI Studio API key starting with 'AIza'. "
            "Set it in .env or run: export GEMINI_API_KEY=\"AIza...\""
        )

    lm = dspy.LM(
        "gemini/gemini-3.5-flash-lite",
        api_key=api_key,
        temperature=0.3,
    )
    dspy.configure(lm=lm)

    preset = PRESETS[args.preset]
    TaskSignature = preset["signature"]
    JudgeSignature = preset["judge"]
    trainset = preset["trainset"]
    valset = preset["valset"]

    rubric_fields = [
        name
        for name, field in JudgeSignature.output_fields.items()
        if name != "actual_response"
    ]

    class DomainAssistant(dspy.Module):
        def __init__(self):
            super().__init__()
            self.respond = dspy.Predict(TaskSignature)

        def forward(self, user_request):
            return self.respond(user_request=user_request)

    judge = dspy.Predict(JudgeSignature)

    def rubric_metric(example, prediction, trace=None):
        time.sleep(0.5)
        verdict = judge(
            user_request=example.user_request,
            actual_response=prediction.final_response,
        )
        passed = sum(1 for field in rubric_fields if bool(getattr(verdict, field, False)))
        return passed / len(rubric_fields)

    print(
        f"\n[*] Compiling preset: '{args.preset}' "
        f"({len(trainset)} train / {len(valset)} val)..."
    )

    optimizer = dspy.MIPROv2(
        metric=rubric_metric,
        auto=None,
        num_candidates=4,
        init_temperature=1.0,
        num_threads=1,
    )

    compiled = optimizer.compile(
        DomainAssistant(),
        trainset=trainset,
        valset=valset,
        num_trials=args.trials,
        max_bootstrapped_demos=2,
        max_labeled_demos=2,
        minibatch=False,
    )

    json_path = f"compiled_{args.preset}.json"
    compiled.save(json_path)

    with open(json_path) as f:
        data = json.load(f)

    winning_prompt = data["respond"]["signature"]["instructions"]

    with open("compiled_prompts.md", "a", encoding="utf-8") as md:
        md.write(f"\n## Preset: `{args.preset}`\n\n```text\n{winning_prompt}\n```\n")

    print("\n================ WINNING SYSTEM PROMPT ================\n")
    print(winning_prompt)
    print("\n========================================================")
    print(
        f"[+] Saved JSON to {json_path} "
        "and appended prompt to compiled_prompts.md\n"
    )


if __name__ == "__main__":
    main()
