"""Train character-level baselines and evaluate on the official splits."""
import argparse
import csv
import json
from collections import Counter

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from data import ROOT, Example, load_splits, normalize

RESULTS = ROOT / "results"


def train_classifier(train: list[Example], max_ngram: int = 3):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, max_ngram), min_df=2, sublinear_tf=True),
        LinearSVC(C=1.0, random_state=42, dual="auto"),
    )
    model.fit([normalize(row.text) for row in train], [row.intent for row in train])
    return model


def predict(model, rows: list[Example]) -> list[str]:
    return model.predict([normalize(row.text) for row in rows]).tolist()


def score(rows: list[Example], predictions: list[str]) -> dict:
    expected = [row.intent for row in rows]
    gold_counts = Counter(expected)
    predicted_counts = Counter(predictions)
    correct = Counter(
        gold for gold, prediction in zip(expected, predictions, strict=True)
        if gold == prediction
    )
    per_label_f1 = [
        2 * correct[label] / (gold_count + predicted_counts[label])
        for label, gold_count in gold_counts.items()
    ]
    return {
        "examples": len(rows),
        "intents_in_gold": len(gold_counts),
        "accuracy": sum(correct.values()) / len(rows),
        "macro_f1": sum(per_label_f1) / len(per_label_f1),
    }


def write_json(filename: str, payload: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / filename).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_predictions(
    filename: str, rows: list[Example], columns: dict[str, list[str]]
) -> None:
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / filename).open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["id", "utterance", "gold_intent", *columns])
        for row, *predictions in zip(rows, *columns.values(), strict=True):
            writer.writerow([row.id, row.text, row.intent, *predictions])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="Classify one utterance with the character 1–3 model")
    args = parser.parse_args()
    splits = load_splits()
    train = splits["train"]
    if args.text is not None:
        if not normalize(args.text):
            parser.error("--text must contain an utterance")
        model = train_classifier(train)
        print(model.predict([normalize(args.text)])[0])
        return

    char1 = train_classifier(train, max_ngram=1)
    char123 = train_classifier(train)
    majority = Counter(row.intent for row in train).most_common(1)[0][0]
    train_text = {normalize(row.text) for row in train}
    report = {"sklearn": sklearn.__version__, "majority_intent": majority, "splits": {}}

    for split in ("dev", "test"):
        rows = splits[split]
        columns = {
            "majority": [majority] * len(rows),
            "char_1": predict(char1, rows),
            "char_1_to_3": predict(char123, rows),
        }
        unseen = [i for i, row in enumerate(rows) if normalize(row.text) not in train_text]
        metrics = {
            "all": {name: score(rows, values) for name, values in columns.items()},
            "no_exact_train_match": {
                name: score([rows[i] for i in unseen], [values[i] for i in unseen])
                for name, values in columns.items()
            },
            "exact_train_matches": len(rows) - len(unseen),
        }
        report["splits"][split] = metrics
        for name, values in metrics["all"].items():
            print(f"{split:4s} {name:12s} accuracy={values['accuracy']:.3f} "
                  f"macro-F1={values['macro_f1']:.3f}  n={values['examples']}")
        if split == "test":
            top_confusions = Counter(
                (row.intent, predicted)
                for row, predicted in zip(rows, columns["char_1_to_3"], strict=True)
                if row.intent != predicted
            ).most_common(10)
            report["test_confusions_char_1_to_3"] = [
                {"gold": gold, "predicted": predicted, "count": count}
                for (gold, predicted), count in top_confusions
            ]
            write_predictions("test_predictions.csv", rows, columns)
    write_json("baseline_metrics.json", report)


if __name__ == "__main__":
    main()
