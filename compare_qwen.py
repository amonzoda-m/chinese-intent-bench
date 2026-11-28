"""Compare a local Ollama model and the trained classifier on the same utterances."""
import argparse
import json
import random
from collections import defaultdict
from urllib.error import URLError
from urllib.request import Request, urlopen

from benchmark import predict, score, train_classifier, write_json, write_predictions
from data import Example, load_splits

DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_CHAT = "http://localhost:11434/api/chat"
INVALID = "__invalid__"
SEED = 42


def sample_rows(rows: list[Example], per_intent: int) -> list[Example]:
    by_intent = defaultdict(list)
    for row in rows:
        by_intent[row.intent].append(row)
    rng = random.Random(SEED)
    chosen = []
    for intent in sorted(by_intent):
        group = sorted(by_intent[intent], key=lambda item: item.id)
        chosen.extend(rng.sample(group, k=min(per_intent, len(group))))
    rng.shuffle(chosen)
    return chosen


def classify_qwen(text: str, model: str, labels: list[str], timeout: float) -> str:
    schema = {
        "type": "object",
        "properties": {"intent": {"type": "string", "enum": labels}},
        "required": ["intent"],
        "additionalProperties": False,
    }
    request_body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "判断用户对语音助手发出这句话时的意图。"
                    "从下列意图标签中选择最合适的一个，并以 JSON 对象返回 intent 字段。\n"
                    + "\n".join(labels)
                ),
            },
            {"role": "user", "content": text},
        ],
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "seed": SEED, "num_predict": 64},
    }
    request = Request(
        OLLAMA_CHAT,
        data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    if not isinstance(reply, dict) or not isinstance(reply.get("message"), dict):
        raise ValueError("Ollama returned an unexpected response.")
    try:
        result = json.loads(reply["message"].get("content", ""))
    except (json.JSONDecodeError, TypeError):
        return INVALID
    if isinstance(result, dict) and result.get("intent") in labels:
        return result["intent"]
    return INVALID


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--per-intent", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Run only the first N sampled rows for a quick check")
    parser.add_argument("--timeout", type=float, default=180, help="Seconds per Ollama request")
    args = parser.parse_args()
    if args.per_intent < 1 or args.timeout <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("--per-intent, --limit and --timeout must be positive")

    splits = load_splits()
    train = splits["train"]
    labels = sorted({row.intent for row in train})
    rows = sample_rows(splits[args.split], args.per_intent)[:args.limit]
    baseline = predict(train_classifier(train), rows)
    generated = []
    for row in rows:
        try:
            generated.append(classify_qwen(row.text, args.model, labels, args.timeout))
        except (OSError, URLError, ValueError) as error:
            parser.exit(
                1,
                f"Ollama request failed for example {row.id}: {error}\n"
                f"Check that Ollama is running and the model is installed: {args.model}\n",
            )
        if len(generated) % 10 == 0 or len(generated) == len(rows):
            print(f"Qwen {len(generated)}/{len(rows)}", flush=True)

    report = {
        "split": args.split,
        "model": args.model,
        "seed": SEED,
        "max_per_intent": args.per_intent,
        "limit": args.limit,
        "char_1_to_3": score(rows, baseline),
        "qwen": score(rows, generated),
        "invalid_qwen_outputs": generated.count(INVALID),
    }
    run_name = f"qwen_{args.split}"
    if args.limit is not None:
        run_name += "_preview"
    write_predictions(
        f"{run_name}_predictions.csv",
        rows,
        {"char_1_to_3": baseline, "qwen": generated},
    )
    write_json(f"{run_name}_metrics.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
