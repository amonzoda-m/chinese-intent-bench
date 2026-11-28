"""Download and load the Simplified Chinese partition of MASSIVE 1.0."""
import hashlib
import json
import shutil
import tarfile
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "zh-CN.jsonl"
SOURCE_URL = (
    "https://amazon-massive-nlu-dataset.s3.amazonaws.com/"
    "amazon-massive-dataset-1.0.tar.gz"
)
ARCHIVE_SHA256 = "7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8"
ARCHIVE_FILES = {
    "1.0/data/zh-CN.jsonl": DATA_FILE.name,
    "1.0/LICENSE": "LICENSE-MASSIVE",
}


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    intent: str


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def load_splits() -> dict[str, list[Example]]:
    if not DATA_FILE.is_file():
        raise SystemExit("Run python data.py to download the MASSIVE Chinese data.")
    splits: dict[str, list[Example]] = {"train": [], "dev": [], "test": []}
    with DATA_FILE.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            splits[row["partition"]].append(Example(row["id"], row["utt"], row["intent"]))
    return splits


def download() -> None:
    DATA_FILE.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA_FILE.parent) as temporary:
        staging = Path(temporary)
        archive_path = staging / "massive.tar.gz"
        with urlopen(SOURCE_URL, timeout=60) as response, archive_path.open("wb") as target:
            shutil.copyfileobj(response, target)
        if hashlib.sha256(archive_path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("The download did not match the pinned MASSIVE 1.0 archive.")

        with tarfile.open(archive_path, mode="r:gz") as archive:
            for member, name in ARCHIVE_FILES.items():
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Cannot read {member} from the MASSIVE archive.")
                with source, (staging / name).open("wb") as target:
                    shutil.copyfileobj(source, target)

        (staging / "LICENSE-MASSIVE").replace(DATA_FILE.parent / "LICENSE-MASSIVE")
        (staging / DATA_FILE.name).replace(DATA_FILE)


if __name__ == "__main__":
    try:
        download()
    except (OSError, ValueError, tarfile.TarError, KeyError) as error:
        raise SystemExit(f"Dataset download failed: {error}") from error
    for name, rows in load_splits().items():
        print(f"{name:5s} {len(rows):,} examples, {len({row.intent for row in rows})} intents")
