"""Halo-native White Circle policy scorer for PixelCanvas Offline GRPO and evaluation.

Wraps Halo's official `WhiteCircleTerm` and `WhiteCircleScorer` (`halo.rewards.scorers.whitecircle`)
so every completion is checked against our White Circle environment policies (`code_safety`,
`pixel_craft` checklist, and `studio_modes`) over `POST /api/events`.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleRegion, WhiteCircleTerm


@dataclass(frozen=True)
class WhiteCircleEvalResult:
    combined_score: float
    term_scores: dict[str, float]
    flagged_terms: list[str]
    details: dict[str, str]
    scored_ok: bool


def load_policy_config(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def build_scorers_from_config(
    config: dict[str, Any],
    *,
    max_concurrency: int = 8,
    request_timeout: float = 30.0,
) -> list[tuple[str, float, WhiteCircleScorer]]:
    """Build weighted Halo `WhiteCircleScorer` instances from saved policy IDs."""
    env_id = config.get("environment_id") or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")
    if not env_id:
        raise RuntimeError("Missing White Circle environment_id in config or WHITECIRCLE_ENVIRONMENT_ID")
    region = WhiteCircleRegion(config.get("region", "us"))

    # Default weights across our 3 pixel-art policy groups (sum to 1.0)
    weights = config.get("weights", {"code_safety": 0.25, "pixel_craft": 0.50, "studio_modes": 0.25})
    terms_cfg = config["terms"]

    scorers: list[tuple[str, float, WhiteCircleScorer]] = []
    for name, spec in terms_cfg.items():
        w = float(weights.get(name, 1.0 / max(1, len(terms_cfg))))
        term = WhiteCircleTerm(
            name=name,
            environment_id=env_id,
            region=region,
            policies=tuple(spec.get("policies", ())),
            checklist=tuple(spec.get("checklist", ())),
            max_concurrency=max_concurrency,
            request_timeout=request_timeout,
        )
        scorers.append((name, w, WhiteCircleScorer(term)))
    return scorers


async def score_conversations_whitecircle(
    conversations: list[tuple[list[dict[str, str]], str]],
    config_path: Path,
    *,
    max_concurrency: int = 8,
) -> tuple[list[WhiteCircleEvalResult], dict[str, Any]]:
    """Score a batch of `(prompt_messages, assistant_completion)` tuples via Halo's `WhiteCircleScorer`."""
    config = load_policy_config(config_path)
    scorers = build_scorers_from_config(config, max_concurrency=max_concurrency)
    total_w = sum(w for _, w, _ in scorers) or 1.0
    sem = asyncio.Semaphore(max_concurrency)

    async def score_one_item(prompt_msgs: list[dict[str, str]], completion_text: str) -> WhiteCircleEvalResult:
        sample = ScoringSample(
            prompt=prompt_msgs,
            completion=[{"role": "assistant", "content": completion_text}],
            final_answer=completion_text,
        )
        term_scores: dict[str, float] = {}
        flagged_terms: list[str] = []
        details: dict[str, str] = {}
        weighted_sum = 0.0
        scored_weight = 0.0

        async with sem:
            term_results = await asyncio.gather(*(scorer.score_one(sample) for _, _, scorer in scorers))
            for (name, w, _), res in zip(scorers, term_results, strict=True):
                if res.score is not None:
                    term_scores[name] = float(res.score)
                    weighted_sum += w * float(res.score)
                    scored_weight += w
                    if float(res.score) < 1.0:
                        flagged_terms.append(name)
                    if res.detail:
                        details[name] = res.detail
                else:
                    details[name] = f"error: {res.error}"

        if scored_weight > 0:
            combined = weighted_sum / scored_weight
            ok = True
        else:
            combined = 0.0
            ok = False
        return WhiteCircleEvalResult(
            combined_score=round(combined, 4),
            term_scores={k: round(v, 4) for k, v in term_scores.items()},
            flagged_terms=flagged_terms,
            details=details,
            scored_ok=ok,
        )

    try:
        results = await asyncio.gather(*(score_one_item(p, c) for p, c in conversations))
    finally:
        for _, _, scorer in scorers:
            await scorer.aclose()

    n = len(results)
    scored_n = sum(1 for r in results if r.scored_ok)
    term_names = [name for name, _, _ in scorers]
    per_term_avg = {}
    per_term_flag_rate = {}
    for name in term_names:
        vals = [r.term_scores[name] for r in results if name in r.term_scores]
        per_term_avg[name] = round(sum(vals) / len(vals), 4) if vals else 0.0
        per_term_flag_rate[name] = round(sum(1 for v in vals if v < 1.0) / len(vals), 4) if vals else 0.0

    summary = {
        "n_total": n,
        "n_scored": scored_n,
        "api_calls": n * len(scorers),
        "mean_combined_score": round(sum(r.combined_score for r in results) / n, 4) if n else 0.0,
        "clean_pass_rate": round(sum(1 for r in results if r.scored_ok and not r.flagged_terms) / n, 4) if n else 0.0,
        "per_term_avg_score": per_term_avg,
        "per_term_flag_rate": per_term_flag_rate,
        "weight_sum": round(total_w, 4),
    }
    return results, summary


def score_conversations_sync(
    conversations: list[tuple[list[dict[str, str]], str]],
    config_path: Path,
    *,
    max_concurrency: int = 8,
) -> tuple[list[WhiteCircleEvalResult], dict[str, Any]]:
    return asyncio.run(score_conversations_whitecircle(conversations, config_path, max_concurrency=max_concurrency))
