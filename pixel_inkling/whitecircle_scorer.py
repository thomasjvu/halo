"""Halo-native White Circle policy scorer for PixelCanvas Offline GRPO and evaluation.

Uses Halo's `conversation_events` and the White Circle `AsyncWhiteCircle` SDK (`POST /api/events`)
with a single request per completion (evaluating all 3 policy groups — `code_safety`, `pixel_craft`
checklist, and `studio_modes` — in one call instead of 3x redundant calls), smooth rate-limit
pacing, and automatic exponential backoff on rate-limit status verdicts.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import MAX_EVENTS_PER_REQUEST, conversation_events, require_whitecircle
from halo.rewards.terms import View


@dataclass(frozen=True)
class WhiteCircleEvalResult:
    combined_score: float
    term_scores: dict[str, float]
    flagged_terms: list[str]
    flagged_policies: list[str]
    details: dict[str, str]
    scored_ok: bool


def load_policy_config(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


async def score_conversations_whitecircle(
    conversations: list[tuple[list[dict[str, str]], str]],
    config_path: Path,
    *,
    max_concurrency: int = 3,
    min_interval_s: float = 0.30,
    max_retries: int = 6,
) -> tuple[list[WhiteCircleEvalResult], dict[str, Any]]:
    """Score a batch of `(prompt_messages, assistant_completion)` tuples via White Circle `POST /api/events`."""
    config = load_policy_config(config_path)
    env_id = config.get("environment_id") or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not env_id or not api_key:
        raise RuntimeError("Missing WHITECIRCLE_API_KEY or WHITECIRCLE_ENVIRONMENT_ID")

    region = config.get("region", "us")
    weights = config.get("weights", {"code_safety": 0.25, "pixel_craft": 0.50, "studio_modes": 0.25})
    terms_cfg: dict[str, dict[str, list[str]]] = config["terms"]

    wc = require_whitecircle()
    client = wc.AsyncWhiteCircle(
        api_key=api_key,
        environment_id=env_id,
        region=region,
        timeout=30.0,
        max_retries=2,
    )

    sem = asyncio.Semaphore(max_concurrency)
    pace_lock = asyncio.Lock()
    last_send = [0.0]
    api_calls = [0]
    done_count = [0]

    async def pace() -> None:
        async with pace_lock:
            now = time.monotonic()
            wait = min_interval_s - (now - last_send[0])
            if wait > 0:
                await asyncio.sleep(wait)
            last_send[0] = time.monotonic()

    async def score_one_item(prompt_msgs: list[dict[str, str]], completion_text: str) -> WhiteCircleEvalResult:
        if not completion_text or not completion_text.strip():
            return WhiteCircleEvalResult(0.0, {}, list(terms_cfg.keys()), [], {"empty": "empty completion"}, False)

        sample = ScoringSample(
            prompt=prompt_msgs,
            completion=[{"role": "assistant", "content": completion_text}],
            final_answer=completion_text,
        )
        events, policy_ids = conversation_events(sample, View.FINAL)
        if not policy_ids:
            return WhiteCircleEvalResult(0.0, {}, list(terms_cfg.keys()), [], {"empty": "no policy events"}, False)

        last_err = ""
        for attempt in range(max_retries):
            async with sem:
                await pace()
                session = uuid.uuid4().hex
                results_map: dict[str, Any] = {}
                try:
                    for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
                        chunk = events[start : start + MAX_EVENTS_PER_REQUEST]
                        api_calls[0] += 1
                        batch = await client.events.check_many(chunk, external_session_id=session)
                        for res in batch.results:
                            results_map[res.event_id] = res
                except Exception as exc:
                    last_err = str(exc)
                    backoff = min(16.0, 1.0 * (2**attempt))
                    await asyncio.sleep(backoff)
                    continue

            # Verify verdicts on completion's events
            checked = [results_map.get(eid) for eid in policy_ids]
            rate_limited = any(
                r is not None and r.status == "failed" and "rate limit" in str(r.note or "").lower()
                for r in checked
            )
            if rate_limited:
                last_err = "rate limit exceeded"
                backoff = min(20.0, 1.5 * (2**attempt))
                await asyncio.sleep(backoff)
                continue

            if any(r is None or r.status != "completed" or r.flagged is None for r in checked):
                notes = [f"{getattr(r, 'status', None)}:{getattr(r, 'note', '')}" for r in checked]
                last_err = "; ".join(notes)
                backoff = min(10.0, 1.0 * (2**attempt))
                await asyncio.sleep(backoff)
                continue

            violated: dict[str, bool] = {}
            names: dict[str, str] = {}
            for r in checked:
                for pid, outcome in (r.policies or {}).items():
                    violated[pid] = violated.get(pid, False) or bool(outcome.flagged)
                    names[pid] = outcome.name

            if not violated:
                last_err = "no policy verdicts returned"
                break

            term_scores: dict[str, float] = {}
            flagged_terms: list[str] = []
            flagged_policies: list[str] = []
            details: dict[str, str] = {}
            weighted_sum = 0.0
            scored_weight = 0.0

            for tname, spec in terms_cfg.items():
                listed = spec.get("checklist") or spec.get("policies") or []
                present = [pid for pid in listed if pid in violated]
                if not present:
                    continue
                broken = [names[pid] for pid in present if violated[pid]]
                tscore = 1.0 - (len(broken) / len(present))
                term_scores[tname] = round(tscore, 4)
                w = float(weights.get(tname, 1.0 / max(1, len(terms_cfg))))
                weighted_sum += w * tscore
                scored_weight += w
                if broken:
                    flagged_terms.append(tname)
                    flagged_policies.extend(broken)
                    details[tname] = ", ".join(broken)

            combined = weighted_sum / scored_weight if scored_weight > 0 else 0.0
            done_count[0] += 1
            if done_count[0] % 25 == 0 or done_count[0] == len(conversations):
                print(
                    f"[whitecircle {done_count[0]}/{len(conversations)}] calls={api_calls[0]}",
                    flush=True,
                )
            return WhiteCircleEvalResult(
                combined_score=round(combined, 4),
                term_scores=term_scores,
                flagged_terms=flagged_terms,
                flagged_policies=flagged_policies,
                details=details,
                scored_ok=scored_weight > 0,
            )

        return WhiteCircleEvalResult(0.0, {}, list(terms_cfg.keys()), [], {"error": last_err}, False)

    try:
        results = await asyncio.gather(*(score_one_item(p, c) for p, c in conversations))
    finally:
        await client.close()

    n = len(results)
    scored = [r for r in results if r.scored_ok]
    n_scored = len(scored)
    term_names = list(terms_cfg.keys())
    per_term_avg = {}
    per_term_flag_rate = {}
    for name in term_names:
        vals = [r.term_scores[name] for r in scored if name in r.term_scores]
        per_term_avg[name] = round(sum(vals) / len(vals), 4) if vals else 0.0
        per_term_flag_rate[name] = round(sum(1 for v in vals if v < 1.0) / len(vals), 4) if vals else 0.0

    # Top violated policies breakdown for analysis
    policy_counts: dict[str, int] = {}
    for r in scored:
        for pname in r.flagged_policies:
            policy_counts[pname] = policy_counts.get(pname, 0) + 1

    summary = {
        "n_total": n,
        "n_scored": n_scored,
        "api_calls": api_calls[0],
        "mean_combined_score": round(sum(r.combined_score for r in scored) / max(1, n_scored), 4),
        "clean_pass_rate": round(sum(1 for r in scored if not r.flagged_terms) / max(1, n_scored), 4),
        "per_term_avg_score": per_term_avg,
        "per_term_flag_rate": per_term_flag_rate,
        "policy_flag_counts": dict(sorted(policy_counts.items(), key=lambda kv: -kv[1])),
    }
    return results, summary


def score_conversations_sync(
    conversations: list[tuple[list[dict[str, str]], str]],
    config_path: Path,
    *,
    max_concurrency: int = 3,
    min_interval_s: float = 0.30,
) -> tuple[list[WhiteCircleEvalResult], dict[str, Any]]:
    return asyncio.run(
        score_conversations_whitecircle(
            conversations,
            config_path,
            max_concurrency=max_concurrency,
            min_interval_s=min_interval_s,
        )
    )
