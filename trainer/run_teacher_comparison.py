#!/usr/bin/env python3
"""Run one 20k baseline and parallel 3k/8k teacher comparisons on the same FEN set.

The command is resumable: completed label files with matching manifests are
reused, and interrupted sequential/parallel labelers are resumed from their
checkpoints. All three labels are compared against the same 20k baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run(command: list[str]) -> None:
    print("\n[teacher-comparison] " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def verify_complete(path: Path, *, parallel: bool, nodes: int, source_sha: str,
                    engine_sha: str, workers: int, threads: int, hash_mb: int,
                    timeout: float, checkpoint_every: int) -> bool:
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    manifest = load_json(manifest_path)
    if not path.is_file() or not manifest:
        return False
    config = manifest.get("config", {})
    return bool(
        manifest.get("complete", True)
        and int(config.get("nodes", -1)) == nodes
        and config.get("source_sha256") == source_sha
        and config.get("engine_sha256") == engine_sha
        and int(config.get("hash", -1)) == hash_mb
        and float(config.get("timeout", 120.0)) == timeout
        and (parallel is False or int(config.get("workers", -1)) == workers)
        and int(config.get("threads_per_worker" if parallel else "threads", -1)) == threads
        and int(config.get("checkpoint_every", -1)) == checkpoint_every
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candidates", type=Path)
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--baseline-nodes", type=int, default=20_000)
    ap.add_argument("--candidate-nodes", type=int, nargs="+", default=[3_000, 8_000])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1, help="threads por processo paralelo; baseline usa o mesmo número")
    ap.add_argument("--hash", type=int, default=16, help="MiB por processo")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    args = ap.parse_args()

    candidates = args.candidates.expanduser().resolve()
    engine = args.engine.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not candidates.is_file() or not engine.is_file():
        ap.error("arquivo de candidatas ou executável da Pipe não encontrado")
    if min(args.baseline_nodes, args.workers, args.threads, args.hash, args.checkpoint_every) < 1:
        ap.error("baseline-nodes, workers, threads, hash e checkpoint-every devem ser positivos")
    if not args.candidate_nodes or any(value < 1 for value in args.candidate_nodes):
        ap.error("candidate-nodes precisa conter valores positivos")
    if len(set(args.candidate_nodes)) != len(args.candidate_nodes):
        ap.error("candidate-nodes não pode conter valores repetidos")
    if args.baseline_nodes in args.candidate_nodes:
        ap.error("baseline-nodes não deve repetir um candidate-nodes")

    source_sha = sha256_file(candidates)
    engine_sha = sha256_file(engine)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline = output_dir / f"teacher_{args.baseline_nodes}.jsonl"
    if verify_complete(baseline, parallel=False, nodes=args.baseline_nodes,
                       source_sha=source_sha, engine_sha=engine_sha,
                       workers=1, threads=args.threads, hash_mb=args.hash,
                       timeout=args.timeout, checkpoint_every=args.checkpoint_every):
        print(f"[teacher-comparison] referência já concluída: {baseline}", flush=True)
    else:
        command = [sys.executable, str(HERE / "label_positions.py"), str(candidates),
                   "--engine", str(engine), "--output", str(baseline),
                   "--nodes", str(args.baseline_nodes), "--hash", str(args.hash),
                   "--threads", str(args.threads), "--timeout", str(args.timeout),
                   "--checkpoint-every", str(args.checkpoint_every)]
        state_path = baseline.with_suffix(baseline.suffix + ".state.json")
        manifest_path = baseline.with_suffix(baseline.suffix + ".manifest.json")
        if state_path.is_file() and baseline.is_file() and not (load_json(manifest_path) or {}).get("complete"):
            command.append("--resume")
        elif baseline.exists() or manifest_path.exists():
            raise RuntimeError(f"referência parcial/incompatível em {baseline}; remova os arquivos dela ou restaure o checkpoint")
        run(command)

    reports: list[dict[str, Any]] = []
    for nodes in args.candidate_nodes:
        candidate = output_dir / f"teacher_{nodes}_parallel.jsonl"
        if verify_complete(candidate, parallel=True, nodes=nodes,
                           source_sha=source_sha, engine_sha=engine_sha,
                           workers=args.workers, threads=args.threads, hash_mb=args.hash,
                           timeout=args.timeout, checkpoint_every=args.checkpoint_every):
            print(f"[teacher-comparison] candidata já concluída: {candidate}", flush=True)
        else:
            command = [sys.executable, str(HERE / "label_positions_parallel.py"), str(candidates),
                       "--engine", str(engine), "--output", str(candidate),
                       "--nodes", str(nodes), "--hash", str(args.hash),
                       "--workers", str(args.workers), "--threads", str(args.threads),
                       "--timeout", str(args.timeout), "--checkpoint-every", str(args.checkpoint_every)]
            work_dir = candidate.with_name(candidate.name + ".parallel-work")
            manifest_path = candidate.with_suffix(candidate.suffix + ".manifest.json")
            if work_dir.is_dir() and not (load_json(manifest_path) or {}).get("complete"):
                command.append("--resume")
            elif candidate.exists() or manifest_path.exists():
                raise RuntimeError(f"rotulagem paralela parcial/incompatível em {candidate}; remova-a ou restaure .parallel-work")
            run(command)

        report_path = output_dir / f"comparison_{nodes}_vs_{args.baseline_nodes}.json"
        run([sys.executable, str(HERE / "compare_teacher_labels.py"),
             str(baseline), str(candidate), "--output", str(report_path)])
        report = load_json(report_path)
        if report is None:
            raise RuntimeError(f"comparador não produziu relatório: {report_path}")
        overall = report["overall"]
        reports.append({
            "candidate_nodes": nodes,
            "candidate_file": str(candidate),
            "report_file": str(report_path),
            "throughput": report.get("throughput"),
            "cp_metrics": overall.get("centipawn_comparison_only_when_both_are_cp"),
            "mate_metrics": overall.get("mate_comparison_only_when_both_are_mate"),
            "score_type_counts": overall.get("score_type_counts"),
            "best_move_agreement_all_score_types": overall.get("best_move_agreement_all_score_types"),
        })

    summary = {
        "baseline_nodes": args.baseline_nodes,
        "baseline_file": str(baseline),
        "candidates": reports,
        "decision": "Nenhum limite é aprovado automaticamente; considerar erro CP sem mate, direção/distância de mate, estabilidade por fase e throughput.",
    }
    summary_path = output_dir / "teacher_comparison_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n[teacher-comparison] resumo:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Relatório consolidado: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
