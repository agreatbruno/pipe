#!/usr/bin/env python3
"""Compare teacher labels without mixing UCI mate scores with centipawns.

The ``score_cp`` JSON field also stores the raw UCI ``score mate N`` value when
``mate_score`` is true. Those values are not centipawns and must never enter CP
correlation/error statistics. This report separates CP-vs-CP, mate-vs-mate,
and CP-vs-mate cases.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_rows(path: Path) -> dict[tuple[str, int, str], dict[str, Any]]:
    rows: dict[tuple[str, int, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_no, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            item = json.loads(raw)
            key = (str(item["game_id"]), int(item["ply"]), str(item["fen"]))
            if key in rows:
                raise ValueError(f"{path}:{line_no}: posição duplicada no arquivo rotulado")
            if "score_cp" not in item:
                raise ValueError(f"{path}:{line_no}: score_cp ausente")
            float(item["score_cp"])
            rows[key] = item
    return rows


def _is_mate(row: dict[str, Any]) -> bool:
    value = row.get("mate_score", False)
    if not isinstance(value, bool):
        raise ValueError("mate_score deve ser booleano quando presente")
    return value


def _safe_corr(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def summarize(name: str, baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    if len(baseline) != len(candidate):
        raise ValueError("pares baseline/candidate precisam ter o mesmo tamanho")

    cp_pairs: list[tuple[float, float]] = []
    both_mate: list[tuple[int, int]] = []
    cp_mate_mismatch = 0
    baseline_mates = 0
    candidate_mates = 0
    bestmove_pairs: list[tuple[str, str]] = []

    for left, right in zip(baseline, candidate):
        left_mate = _is_mate(left)
        right_mate = _is_mate(right)
        left_score = float(left["score_cp"])
        right_score = float(right["score_cp"])
        baseline_mates += int(left_mate)
        candidate_mates += int(right_mate)
        if not left_mate and not right_mate:
            cp_pairs.append((left_score, right_score))
        elif left_mate and right_mate:
            both_mate.append((int(left_score), int(right_score)))
        else:
            cp_mate_mismatch += 1
        left_move = left.get("best_move_uci")
        right_move = right.get("best_move_uci")
        if left_move and right_move:
            bestmove_pairs.append((str(left_move), str(right_move)))

    cp_left = np.asarray([pair[0] for pair in cp_pairs], dtype=np.float64)
    cp_right = np.asarray([pair[1] for pair in cp_pairs], dtype=np.float64)
    if len(cp_pairs):
        differences = cp_right - cp_left
        absolute = np.abs(differences)
        cp_metrics: dict[str, Any] = {
            "positions": len(cp_pairs),
            "score_correlation_pearson": _safe_corr(cp_left, cp_right),
            "mean_abs_score_difference_cp": float(absolute.mean()),
            "median_abs_score_difference_cp": float(np.median(absolute)),
            "p95_abs_score_difference_cp": float(np.percentile(absolute, 95)),
            "max_abs_score_difference_cp": float(absolute.max()),
            "mean_signed_difference_cp": float(differences.mean()),
        }
    else:
        cp_metrics = {
            "positions": 0,
            "score_correlation_pearson": None,
            "mean_abs_score_difference_cp": None,
            "median_abs_score_difference_cp": None,
            "p95_abs_score_difference_cp": None,
            "max_abs_score_difference_cp": None,
            "mean_signed_difference_cp": None,
        }

    if both_mate:
        same_direction = [np.sign(left) == np.sign(right) for left, right in both_mate]
        same_direction_pairs = [
            (left, right) for (left, right), same in zip(both_mate, same_direction) if same
        ]
        mate_distance_differences = [abs(abs(right) - abs(left)) for left, right in same_direction_pairs]
        mate_metrics: dict[str, Any] = {
            "both_report_mate": len(both_mate),
            "same_mate_direction": int(sum(same_direction)),
            "mate_direction_agreement": float(np.mean(same_direction)),
            "same_direction_distance_pairs": len(same_direction_pairs),
            "mean_abs_mate_distance_difference_uci_units": (
                float(np.mean(mate_distance_differences)) if mate_distance_differences else None
            ),
            "max_abs_mate_distance_difference_uci_units": (
                int(max(mate_distance_differences)) if mate_distance_differences else None
            ),
        }
    else:
        mate_metrics = {
            "both_report_mate": 0,
            "same_mate_direction": 0,
            "mate_direction_agreement": None,
            "same_direction_distance_pairs": 0,
            "mean_abs_mate_distance_difference_uci_units": None,
            "max_abs_mate_distance_difference_uci_units": None,
        }

    bestmove_agreement = None
    if bestmove_pairs:
        bestmove_agreement = sum(left == right for left, right in bestmove_pairs) / len(bestmove_pairs)

    return {
        "phase": name,
        "matched_positions": len(baseline),
        "score_type_counts": {
            "baseline_mate_scores": baseline_mates,
            "candidate_mate_scores": candidate_mates,
            "both_cp": len(cp_pairs),
            "both_mate": len(both_mate),
            "cp_vs_mate_type_mismatch": cp_mate_mismatch,
        },
        "centipawn_comparison_only_when_both_are_cp": cp_metrics,
        "mate_comparison_only_when_both_are_mate": mate_metrics,
        "best_move_agreement_all_score_types": bestmove_agreement,
        "best_move_pairs_compared": len(bestmove_pairs),
    }


def read_manifest(jsonl_path: Path) -> dict[str, Any] | None:
    manifest_path = jsonl_path.with_suffix(jsonl_path.suffix + ".manifest.json")
    if not manifest_path.is_file():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def throughput_info(path: Path, manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    if not manifest:
        return None
    elapsed = manifest.get("elapsed_seconds")
    count = manifest.get("positions_labelled", manifest.get("written"))
    if elapsed is None or count is None or float(elapsed) <= 0:
        return {"elapsed_seconds": elapsed, "positions_labelled": count, "positions_per_second": None}
    return {
        "elapsed_seconds": float(elapsed),
        "positions_labelled": int(count),
        "positions_per_second": float(count) / float(elapsed),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path, help="rotulagem de referência, por exemplo 20000 nós")
    ap.add_argument("candidate", type=Path, help="rotulagem a comparar, por exemplo 3000 ou 8000 nós")
    ap.add_argument("--output", type=Path, help="salvar relatório JSON; omitido = stdout")
    args = ap.parse_args()
    for path in (args.baseline, args.candidate):
        if not path.is_file():
            ap.error(f"arquivo não encontrado: {path}")

    baseline_rows = load_rows(args.baseline)
    candidate_rows = load_rows(args.candidate)
    common_keys = sorted(set(baseline_rows) & set(candidate_rows))
    if not common_keys:
        ap.error("os arquivos não têm posições correspondentes (game_id/ply/FEN)")
    missing_baseline = len(set(candidate_rows) - set(baseline_rows))
    missing_candidate = len(set(baseline_rows) - set(candidate_rows))
    base = [baseline_rows[key] for key in common_keys]
    cand = [candidate_rows[key] for key in common_keys]

    by_phase: dict[str, Any] = {}
    for phase in ("opening", "middlegame", "endgame"):
        indices = [i for i, row in enumerate(base) if row.get("phase") == phase]
        if indices:
            by_phase[phase] = summarize(phase, [base[i] for i in indices], [cand[i] for i in indices])

    baseline_manifest = read_manifest(args.baseline)
    candidate_manifest = read_manifest(args.candidate)
    baseline_speed = throughput_info(args.baseline, baseline_manifest)
    candidate_speed = throughput_info(args.candidate, candidate_manifest)
    speedup = None
    if baseline_speed and candidate_speed:
        base_rate = baseline_speed.get("positions_per_second")
        candidate_rate = candidate_speed.get("positions_per_second")
        if base_rate and candidate_rate:
            speedup = candidate_rate / base_rate

    report = {
        "baseline": str(args.baseline.resolve()),
        "candidate": str(args.candidate.resolve()),
        "baseline_positions": len(baseline_rows),
        "candidate_positions": len(candidate_rows),
        "matched_positions": len(common_keys),
        "candidate_only": missing_baseline,
        "baseline_only": missing_candidate,
        "throughput": {
            "baseline": baseline_speed,
            "candidate": candidate_speed,
            "candidate_speedup_vs_baseline": speedup,
        },
        "overall": summarize("overall", base, cand),
        "by_phase": by_phase,
        "interpretation": (
            "CP metrics exclude every pair where either teacher reports score mate. Mate direction and distance "
            "are reported separately and are never converted to centipawns. Best-move agreement is diagnostic, "
            "not a direct measure of NNUE evaluation-target quality. Descriptive comparison does not prove Elo."
        ),
    }
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
