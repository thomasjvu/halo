"""Check that eval banks share no prompt, near-prompt or subject noun with any training JSONL.

python -m pixel_inkling.check_eval_overlap --train 'data/train_*.jsonl' --eval pixel_inkling/eval_banks/fresh_*.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path
from typing import Any

NEAR_DUPLICATE_JACCARD = 0.5


def _words(text: str) -> list[str]:
    # edit and refine turns embed the previous script; only the prose around it is a prompt
    return re.findall(r"[a-z0-9]+", re.sub(r"```.*?```", " ", text, flags=re.S).lower())


def _user_turns(row: dict[str, Any]) -> list[str]:
    messages = row.get("messages") or (row["prompt"] if isinstance(row.get("prompt"), list) else [])
    turns = []
    for message in messages:
        if message.get("role") == "user":
            content = message["content"]
            turns.append(content if isinstance(content, str) else " ".join(p.get("text", "") for p in content))
    return turns


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_training(paths: list[str]) -> tuple[set[str], set[str], set[str]]:
    """Return (prompts, user turns, vocabulary) over every training row."""
    prompts: set[str] = set()
    turns: set[str] = set()
    vocabulary: set[str] = set()
    for path in paths:
        for row in _read_jsonl(path):
            fields = [row[k] for k in ("prompt", "instruction", "base_prompt") if isinstance(row.get(k), str)]
            for field in fields:
                prompts.add(" ".join(_words(field)))
            user_turns = _user_turns(row)
            for text in fields + user_turns:
                vocabulary.update(_words(text))
            turns.update(" ".join(_words(text)) for text in user_turns)
    prompts.discard("")
    return prompts, turns, vocabulary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", nargs="+", required=True, help="training JSONL paths or globs")
    parser.add_argument("--eval", nargs="+", required=True, help="eval JSONL paths or globs")
    args = parser.parse_args()

    train_paths = sorted({p for pattern in args.train for p in glob.glob(pattern)})
    eval_paths = sorted({p for pattern in args.eval for p in glob.glob(pattern)})
    if not train_paths or not eval_paths:
        raise SystemExit("no training or eval files matched")
    prompts, turns, vocabulary = _load_training(train_paths)
    token_sets = [(p, set(p.split())) for p in prompts]

    failures = 0
    for path in eval_paths:
        rows = _read_jsonl(path)
        worst = 0.0
        for row in rows:
            words = _words(row["prompt"])
            text, tokens = " ".join(words), set(words)
            score, closest = max(((len(tokens & t) / len(tokens | t), p) for p, t in token_sets), default=(0.0, ""))
            worst = max(worst, score)
            reasons = []
            if text in prompts or any(text in turn for turn in turns):
                reasons.append("exact duplicate")
            if score >= NEAR_DUPLICATE_JACCARD:
                reasons.append(f"near duplicate ({score:.2f}) of {closest!r}")
            subject = row.get("subject", "")
            if not subject:
                reasons.append("no subject field")
            elif {subject, f"{subject}s", f"{subject}es"} & vocabulary:
                reasons.append(f"subject {subject!r} appears in training")
            if reasons:
                failures += 1
                print(f"FAIL {row['id']}: {'; '.join(reasons)}")
        print(f"{path}: {len(rows)} items, highest training similarity {worst:.2f}")

    print(f"{len(train_paths)} training files, {len(prompts)} unique prompts, {failures} failing eval items")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
