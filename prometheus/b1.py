"""Frozen Review 061 Experiment B1 comparison on one qualified T4."""
import fcntl
import json
import shutil
from dataclasses import asdict
from hashlib import sha256
from statistics import mean

from .b0 import SPACE
from .gpu_scope import boot, clock, persist
from .memory.canonical import canonical
from .memory.search_history import SearchHold
from .search import Plan, controller_deadline, file_ceiling, run_search, select_strategy
from .storage_budget import size

ARMS = ("random", "tpe", "evolution")
STRATEGY_SPECS = {
    "random": {"name": "random"},
    "tpe": {"name": "tpe", "startup_trials": 2, "max_draws": 16},
    "evolution": {"name": "evolution", "population_size": 2, "tournament_size": 2, "max_draws": 16},
}
# Disjoint (screening, selection, confirmation) triples shared across arms within each block.
BLOCK_SEEDS = ((211, 223, 227), (229, 233, 239), (241, 251, 257))
SEARCH_SEEDS = (7101, 7102, 7103)
DATA_SEED = 101

ARM_SECONDS = 1020
SEARCH_SECONDS = 420
RESERVE_SECONDS = 600
TRIAL_SECONDS = 85
VALIDATION_TRIAL_SECONDS = 180
CANDIDATE_LIMIT = 5
MAX_ARM_MINUTES = 153
MAX_EVALUATIONS = 72

ARM_STORAGE_LIMIT = 3 << 30
ARM_BYTES = 256 << 20
CAP = 4 << 30


def schedule():
    all_seeds = [seed for triple in BLOCK_SEEDS for seed in triple]
    if len(set(all_seeds)) != 9 or any(s in all_seeds for s in (17, 29, 43, 71, 101, 113)):
        raise ValueError("B1 block seed triples must be mutually disjoint")
    entries = []
    for block, triple in enumerate(BLOCK_SEEDS):
        order = ARMS[block:] + ARMS[:block]
        for arm in order:
            entries.append(dict(
                block=block,
                arm=arm,
                seeds=list(triple),
                search_seed=SEARCH_SEEDS[block],
                directory=f"block-{block}-{arm}",
            ))
    return entries


def plan_for(entry):
    screen_seed, select_seed, confirm_seed = entry["seeds"]
    return Plan(
        search_seed=entry["search_seed"],
        seeds=(screen_seed,),
        validation_seeds=(select_seed, confirm_seed),
        epochs=1,
        validation_epochs=4,
        total_seconds=ARM_SECONDS,
        trial_seconds=TRIAL_SECONDS,
        validation_trial_seconds=VALIDATION_TRIAL_SECONDS,
        reserve_seconds=RESERVE_SECONDS,
        candidate_limit=CANDIDATE_LIMIT,
        direction="max",
        storage_limit_bytes=ARM_STORAGE_LIMIT,
        finalists=2,
        output_limit_bytes=ARM_BYTES,
    )


def incremental_storage_check(root, arm_root, index, total_arms, *, post_arm=False):
    used_total = size(root)
    ceiling = (1 << 20) + index * ARM_BYTES
    if used_total > CAP or (not post_arm and
            (used_total > ceiling or used_total + (total_arms-index)*ARM_BYTES > CAP)):
        raise SearchHold("HOLD: B1 incremental storage cap exceeded")
    if post_arm and size(arm_root) > ARM_BYTES:
        raise SearchHold("HOLD: B1 arm exceeded incremental storage allowance")
    if not post_arm and shutil.disk_usage(root).free < (2 << 30) + ARM_STORAGE_LIMIT:
        raise SearchHold("HOLD: insufficient free disk for B1 arm")


def summarize(entries, reports):
    if len(entries) != 9 or len(reports) != 9:
        raise ValueError("Expected nine B1 arm reports")
    arms_summary = []
    by_block = {0: {}, 1: {}, 2: {}}
    total_evals = 0
    total_elapsed_ns = 0
    total_eval_ns = {"search": 0, "validation": 0}
    for entry, report in zip(entries, reports, strict=True):
        evals = report["evaluations"]
        screen_rows = [r for r in evals if r["phase"] == "search"]
        select_seed, confirm_seed = entry["seeds"][1], entry["seeds"][2]
        select_scores = {
            r["candidate"]: r["outcome"]["score"]
            for r in evals
            if r["phase"] == "validation" and r["seed"] == select_seed and r["outcome"]["state"] == "COMPLETE"
        }
        confirm_row = next(
            (r for r in evals if r["phase"] == "validation" and r["seed"] == confirm_seed),
            None,
        )
        confirmation_accuracy = (
            confirm_row["outcome"]["score"]
            if confirm_row is not None and confirm_row["outcome"]["state"] == "COMPLETE"
            else None
        )
        official_test_used = any(
            r["outcome"].get("evidence", {}).get("official_test_used", False)
            for r in evals if r["outcome"]["state"] == "COMPLETE"
        )
        if official_test_used:
            raise SearchHold("HOLD: official test partition appeared in arm evidence")
        if confirmation_accuracy is not None:
            ranks = sorted((r for r in screen_rows if r["outcome"]["state"] == "COMPLETE"),
                           key=lambda r: (-r["outcome"]["score"], r["candidate"]))
            expected = {r["candidate"] for r in ranks[:2]}
            if len(expected) != 2 or set(select_scores) != expected:
                raise SearchHold("HOLD: incomplete finalist comparison with confirmation")
            winner = min(select_scores, key=lambda k: (-select_scores[k], k))
            if winner != confirm_row["candidate"] or winner != report["incumbent"]:
                raise SearchHold("HOLD: confirmation differs from selected winner")
        total_evals += len(evals)
        total_elapsed_ns += report["elapsed_ns"]
        for phase in ("search", "validation"):
            total_eval_ns[phase] += report["evaluation_ns"][phase]
        item = dict(
            block=entry["block"],
            arm=entry["arm"],
            directory=entry["directory"],
            seeds=entry["seeds"],
            status=report["status"],
            screening_count=len(screen_rows),
            proposal_methods=report.get("proposal_methods", []),
            validation_count=len(evals) - len(screen_rows),
            evaluation_count=len(evals),
            selection_scores=select_scores,
            winner=report["incumbent"],
            confirmation_accuracy=confirmation_accuracy,
            failed_evaluations=[dict(candidate=r["candidate"], seed=r["seed"], outcome=r["outcome"])
                                for r in evals if r["outcome"]["state"] != "COMPLETE"],
            elapsed_ns=report["elapsed_ns"],
            phase_elapsed_ns=report.get("phase_elapsed_ns"),
            evaluation_ns=report["evaluation_ns"],
        )
        arms_summary.append(item)
        by_block[entry["block"]][entry["arm"]] = item

    paired_blocks = {}
    incomplete_blocks = []
    pairs = (("tpe", "random"), ("evolution", "random"), ("evolution", "tpe"))
    for block in sorted(by_block):
        block_arms = by_block[block]
        missing = [arm for arm in ARMS if block_arms[arm]["confirmation_accuracy"] is None]
        if missing:
            incomplete_blocks.append(dict(block=block, incomplete_arms=missing))
            continue
        diffs = {
            f"{left}-{right}": block_arms[left]["confirmation_accuracy"] - block_arms[right]["confirmation_accuracy"]
            for left, right in pairs
        }
        paired_blocks[str(block)] = dict(
            scores={arm: block_arms[arm]["confirmation_accuracy"] for arm in ARMS},
            differences=diffs,
        )

    mean_scores = None
    mean_differences = None
    if paired_blocks:
        mean_scores = {
            arm: mean(b["scores"][arm] for b in paired_blocks.values())
            for arm in ARMS
        }
        mean_differences = {
            key: mean(b["differences"][key] for b in paired_blocks.values())
            for key in (f"{left}-{right}" for left, right in pairs)
        }

    return dict(
        version=1,
        protocol="review-061-b1",
        primary_endpoint="confirmation_accuracy",
        official_test_used=False,
        complete_blocks=len(paired_blocks),
        incomplete_blocks=incomplete_blocks,
        paired_blocks=paired_blocks,
        mean_confirmation_accuracy=mean_scores,
        mean_paired_differences=mean_differences,
        counts=dict(
            total_evaluations=total_evals,
            max_evaluations=MAX_EVALUATIONS,
            per_arm={item["directory"]: item["evaluation_count"] for item in arms_summary},
        ),
        costs=dict(
            cumulative_arm_ns=total_elapsed_ns,
            cumulative_arm_minutes=total_elapsed_ns / (60 * 10**9),
            max_arm_minutes=MAX_ARM_MINUTES,
            evaluation_ns=total_eval_ns,
        ),
        arms=arms_summary,
    )


def run(uuid, resume=False):
    entered = clock()
    from .config import ExperimentConfig
    from .search_cuda import EXPERIMENTS, configure

    root = EXPERIMENTS / "experiment-b1"
    if not resume:
        root.mkdir(mode=0o700, exist_ok=False)
    elif not root.is_dir():
        raise SearchHold("HOLD: missing B1 campaign directory")
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with file_ceiling():
            origin_path = root / "origin.json"
            if not resume:
                persist(origin_path, dict(boot=boot(), start_ns=entered))
            if not origin_path.is_file() or origin_path.is_symlink():
                raise SearchHold("HOLD: missing B1 clock origin")
            anchor = json.loads(origin_path.read_bytes())
            if anchor["boot"] != boot() or not 0 < anchor["start_ns"] <= clock():
                raise SearchHold("HOLD: B1 clock continuity lost")
            deadline = anchor["start_ns"] + MAX_ARM_MINUTES * 60 * 10**9
            with controller_deadline(deadline):
                configure(uuid)
            from .search_trainer import KaggleTrainerObjective
            cfg = ExperimentConfig(
                task="classification_accuracy",
                dataset="a_quarter",
                device="cuda",
                cpu_threads=1,
                num_workers=0,
                batch_size=64,
                learning_rate=0.001,
            )
            objective = KaggleTrainerObjective(cfg, DATA_SEED, "accuracy")
            entries = schedule()
            candidates = SPACE.candidates()
            frozen_spec = dict(
                version=1,
                protocol="review-061-b1",
                schedule=entries,
                plans=[asdict(plan_for(e)) for e in entries],
                strategies=STRATEGY_SPECS,
                candidates=candidates,
                space=dict(version=SPACE.version, shape=SPACE.shape,
                           classes=SPACE.classes, max_parameters=SPACE.max_parameters),
                data_seed=DATA_SEED,
                cap_bytes=CAP,
                arm_bytes=ARM_BYTES,
                arm_storage_limit=ARM_STORAGE_LIMIT,
                max_arm_minutes=MAX_ARM_MINUTES,
                max_evaluations=MAX_EVALUATIONS,
            )
            campaign_path = root / "campaign.json"
            if resume:
                if not campaign_path.is_file() or campaign_path.is_symlink():
                    raise SearchHold("HOLD: missing or invalid B1 campaign origin")
                origin = json.loads(campaign_path.read_bytes())
                if (canonical(origin["spec"]) != canonical(frozen_spec)
                        or any(origin[k] != v for k, v in anchor.items())):
                    raise SearchHold("HOLD: frozen B1 specification differs")
            else:
                if any(p.name not in ("campaign.lock","origin.json") for p in root.iterdir()):
                    raise SearchHold("HOLD: unexpected B1 artifacts")
                persist(campaign_path, dict(**anchor, spec=frozen_spec))
                origin = json.loads(campaign_path.read_bytes())

            reports = []
            for index, entry in enumerate(entries):
                arm_root = root / entry["directory"]
                arm_exists = arm_root.exists()
                if arm_exists and not resume:
                    raise SearchHold("HOLD: existing B1 arm directory without --resume")
                if not arm_exists:
                    incremental_storage_check(root, arm_root, index, len(entries), post_arm=False)
                plan = plan_for(entry)
                marker = root / (entry["directory"] + ".grant")
                binding = sha256(canonical([origin,entry])).hexdigest()
                if marker.exists() != arm_exists or marker.is_symlink():
                    raise SearchHold("HOLD: incomplete arm registration or missing ledger")
                if not arm_exists:
                    arm_start = clock()
                    if arm_start + ARM_SECONDS * 10**9 > deadline:
                        raise SearchHold("HOLD: insufficient campaign time for matched arm")
                    persist(marker, dict(start=arm_start, binding=binding))
                grant = json.loads(marker.read_bytes())
                if grant["binding"] != binding or grant["start"] + ARM_SECONDS * 10**9 > deadline:
                    raise SearchHold("HOLD: invalid persistent B1 grant")
                try:
                    report = run_search(
                        arm_root, SPACE, plan, objective, resume=arm_exists,
                        arm_start=grant["start"], campaign_deadline=deadline,
                        strategy_factory=select_strategy(STRATEGY_SPECS[entry["arm"]], plan),
                    )
                except (RuntimeError, TimeoutError, KeyboardInterrupt) as exc:
                    # Preserve verified preceding arms. Unresolved work has no scientific endpoint.
                    status = dict(arm=entry["directory"], reason=f"{type(exc).__name__}: {exc}",
                                  observed_ns=clock(), origin_ns=origin["start_ns"],
                                  completed_arms=[e["directory"] for e in entries[:index]],
                                  interrupted_ledger=str(arm_root.name + "/search.sqlite3"))
                    persist(root / f"interruption-{index}-{status['observed_ns']}.json", status)
                    raise
                incremental_storage_check(root, arm_root, index, len(entries), post_arm=True)
                reports.append(report)

            result = summarize(entries, reports)
            if (result["counts"]["total_evaluations"] > MAX_EVALUATIONS
                    or result["costs"]["cumulative_arm_ns"] > MAX_ARM_MINUTES * 60 * 10**9):
                raise SearchHold("HOLD: B1 evaluation or cumulative arm-time bound exceeded")
            result.update(campaign_start_ns=origin["start_ns"], boot=origin["boot"])
            summary_path = root / "summary.json"
            if summary_path.exists():
                if (summary_path.is_symlink()
                        or summary_path.read_bytes() != json.dumps(
                            result, sort_keys=True, allow_nan=False).encode()):
                    raise SearchHold("HOLD: conflicting B1 summary")
            else:
                persist(summary_path, result)
            return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu_uuid")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.gpu_uuid, args.resume), allow_nan=False))
