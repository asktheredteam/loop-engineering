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


def regenerate_prompt_markdown():
    sections = []
    for preset_name in PRESETS:
        json_path = Path(f"compiled_{preset_name}.json")
        if not json_path.is_file():
            continue

        data = json.loads(json_path.read_text(encoding="utf-8"))
        prompt = "\n".join(
            line.rstrip()
            for line in data["respond"]["signature"]["instructions"].splitlines()
        ).strip()
        validation = data.get("metadata", {}).get("validation", {})
        score_line = (
            f"Validation score: {validation['score']:.2f}%\n\n"
            if "score" in validation
            else ""
        )
        sections.append(
            f"## Preset: `{preset_name}`\n\n"
            f"{score_line}```text\n{prompt}\n```\n"
        )

    Path("compiled_prompts.md").write_text(
        "# Compiled Prompts\n\n" + "\n".join(sections),
        encoding="utf-8",
    )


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
        num_retries=8,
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

    criterion_count = len(rubric_fields) * len(valset)
    passed_criteria = 0
    for example in valset:
        prediction = compiled(user_request=example.user_request)
        verdict = rubric_metric(example, prediction)
        passed_criteria += round(verdict * len(rubric_fields))

    validation_score = 100.0 * passed_criteria / criterion_count
    print(
        f"[+] Validation score for '{args.preset}': {validation_score:.2f}% "
        f"({passed_criteria}/{criterion_count} rubric criteria across {len(valset)} examples)"
    )
    if validation_score < 95.0:
        print("[!] Validation is below 95%; inspect the latest judge and generation traces:")
        lm.inspect_history(n=4)

    json_path = f"compiled_{args.preset}.json"
    compiled.save(json_path)

    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    data.setdefault("metadata", {})["validation"] = {
        "score": validation_score,
        "passed_criteria": passed_criteria,
        "criterion_count": criterion_count,
        "trainset_size": len(trainset),
        "valset_size": len(valset),
    }
    Path(json_path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    winning_prompt = data["respond"]["signature"]["instructions"]
    regenerate_prompt_markdown()

    print("\n================ WINNING SYSTEM PROMPT ================\n")
    print(winning_prompt)
    print("\n========================================================")
    print(
        f"[+] Saved JSON to {json_path} "
        "and regenerated compiled_prompts.md\n"
    )


if __name__ == "__main__":
    main()
