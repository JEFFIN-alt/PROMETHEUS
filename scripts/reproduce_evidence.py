"""CPU-only independent regeneration of headline statistics from public evidence."""
import hashlib
import json
from pathlib import Path
from statistics import mean

from prometheus.b0 import decision as b0_decision
from prometheus.calibration_scores import evaluate as a_evaluate, nominate as a_nominate

PROJECT = Path(__file__).resolve().parents[1]
EVIDENCE = PROJECT / "evidence"
EVIDENCE_FILES = {"experiment_a_replication.json", "experiment_b0.json", "experiment_b1.json"}


def verify_checksums(evidence_dir=EVIDENCE):
    manifest = json.loads((evidence_dir / "checksums.json").read_bytes())
    if set(manifest["files"]) != EVIDENCE_FILES:
        raise ValueError("Incomplete or unexpected evidence checksum coverage")
    for name, expected in manifest["files"].items():
        raw = (evidence_dir / name).read_bytes()
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError(f"Evidence checksum mismatch for {name}")
    return manifest


def reproduce_a(doc):
    runs = doc["runs"]
    main_rows = [r for r in runs if int(r["name"].split("-")[1]) < 48]
    confirm_rows = [r for r in runs if int(r["name"].split("-")[1]) >= 48]
    nomination = a_nominate(main_rows)
    evaluated = a_evaluate(main_rows, nomination, confirm_rows)
    recorded = doc["summary"]
    if (evaluated["accepted_proxy"] != recorded["accepted_proxy"]
            or not evaluated["single_seed"] or not evaluated["prefix_agreement"]
            or abs(evaluated["speedup"] - recorded["speedup"]) > 1e-12):
        raise ValueError("Regenerated Experiment A statistics differ from recorded summary")
    return dict(
        completed=len(runs),
        accepted_proxy=evaluated["accepted_proxy"],
        speedup=round(evaluated["speedup"], 4),
        single_seed=evaluated["single_seed"],
        prefix_agreement=evaluated["prefix_agreement"],
        failures=doc["failures"]["count"],
    )


def reproduce_b0(doc):
    rows = [
        dict(
            job=r["job"],
            accuracy=r["accuracy"],
            loss=r["loss"],
            checkpoint=r["checkpoint"],
            elapsed_ns=r["elapsed_ns"],
        )
        for r in doc["evaluations"]
    ]
    computed = b0_decision(rows, sorted(doc["protocol"]["candidates"]))
    recorded = doc["summary"]
    computed_json = json.loads(json.dumps(computed))
    if (computed_json["decision"] != recorded["decision"]
            or computed_json["comparisons"] != recorded["comparisons"]
            or computed_json["reference_stability"] != recorded["reference_stability"]
            or abs(computed_json["speedup"] - recorded["speedup"]) > 1e-12):
        raise ValueError("Regenerated Experiment B0 statistics differ from recorded summary")
    cnn_means = {
        key: mean(r["accuracy"] for r in rows if r["job"][:2] == ["validation", key])
        for key, model in doc["protocol"]["candidates"].items() if model["family"] == "small_cnn"
    }
    best_cnn = min(cnn_means, key=lambda key: (-cnn_means[key], key))
    return dict(
        evaluations=len(rows),
        decision=computed["decision"],
        correlations=[round(computed["comparisons"][k]["rho"], 4) for k in ("71/71", "71/113", "113/71", "113/113")],
        reference_stability=round(computed["reference_stability"]["rho"], 4),
        top_two_retention=computed["comparisons"]["71/71"]["retention"],
        speedup=round(computed["speedup"], 4),
        best_cnn=doc["protocol"]["candidates"][best_cnn]["parameters"],
        best_cnn_mean_accuracy=round(cnn_means[best_cnn], 6),
        failures=doc["failures"]["count"],
    )


def reproduce_b1(doc):
    arms = doc["arms"]
    paired = {}
    incomplete = []
    tpe_counts = {"startup": 0, "adaptive": 0, "fallback": 0}
    evo_counts = {"initialization": 0, "mutation": 0, "fallback": 0}
    total_evals = 0
    total_arm_ns = 0
    total_failures = 0

    by_block = {0: {}, 1: {}, 2: {}}
    for arm in arms:
        evals = arm["evaluations"]
        total_evals += len(evals)
        total_arm_ns += arm["elapsed_ns"]
        total_failures += sum(1 for e in evals if e["state"] != "COMPLETE")

        screen_seed, select_seed, confirm_seed = arm["seeds"]
        screen_scores = {
            e["candidate"]: e["score"]
            for e in evals if e["phase"] == "search" and e["seed"] == screen_seed and e["state"] == "COMPLETE"
        }
        top2 = sorted(screen_scores, key=lambda k: (-screen_scores[k], k))[:2]
        select_rows = {
            e["candidate"]: e["score"]
            for e in evals if e["phase"] == "validation" and e["seed"] == select_seed and e["state"] == "COMPLETE"
        }
        if set(select_rows) != set(top2) or select_rows != arm["selection_scores"]:
            raise ValueError(f"Selection finalists mismatch for {arm['directory']}")
        winner = min(select_rows, key=lambda k: (-select_rows[k], k)) if select_rows else None
        if winner != arm["winner"]:
            raise ValueError(f"Winner mismatch for {arm['directory']}")
        confirm_row = next(
            (e for e in evals if e["phase"] == "validation" and e["seed"] == confirm_seed),
            None,
        )
        confirm_acc = confirm_row["score"] if confirm_row and confirm_row["state"] == "COMPLETE" else None
        if (confirm_row and confirm_row["candidate"] != winner
                or confirm_acc != arm["confirmation_accuracy"]):
            raise ValueError(f"Confirmation accuracy mismatch for {arm['directory']}")
        by_block[arm["block"]][arm["arm"]] = confirm_acc

        if arm["arm"] == "tpe":
            startup = arm["strategy"]["startup_trials"]
            for trace in arm["proposal_traces"]:
                accepted = trace["sampler_trace"][-1]
                if accepted["method"] == "fallback":
                    tpe_counts["fallback"] += 1
                elif accepted["completed_before_ask"] < startup:
                    tpe_counts["startup"] += 1
                else:
                    tpe_counts["adaptive"] += 1
        elif arm["arm"] == "evolution":
            for trace in arm["proposal_traces"]:
                evo_counts[trace["sampler_trace"][-1]["method"]] += 1

    pairs = (("tpe", "random"), ("evolution", "random"), ("evolution", "tpe"))
    for block in sorted(by_block):
        scores = by_block[block]
        if any(scores.get(a) is None for a in ("random", "tpe", "evolution")):
            incomplete.append(block)
        else:
            paired[str(block)] = {
                "scores": scores,
                "differences": {f"{l}-{r}": scores[l] - scores[r] for l, r in pairs},
            }

    means = {a: mean(paired[b]["scores"][a] for b in paired) for a in ("random", "tpe", "evolution")}
    diffs = {f"{l}-{r}": mean(paired[b]["differences"][f"{l}-{r}"] for b in paired) for l, r in pairs}
    recorded = doc["summary"]
    for arm_name, value in means.items():
        if abs(value - recorded["mean_confirmation_accuracy"][arm_name]) > 1e-12:
            raise ValueError(f"Mean confirmation mismatch for {arm_name}")
    if (total_evals != recorded["counts"]["total_evaluations"]
            or len(paired) != recorded["complete_blocks"]
            or incomplete != recorded["incomplete_blocks"]
            or total_failures != 0):
        raise ValueError("Regenerated Experiment B1 counts differ from recorded summary")
    return dict(
        evaluations=total_evals,
        complete_blocks=len(paired),
        incomplete_blocks=incomplete,
        failures=total_failures,
        cumulative_arm_minutes=round(total_arm_ns / (60 * 10**9), 4),
        mean_confirmation_accuracy={k: round(v, 6) for k, v in means.items()},
        mean_paired_differences={k: round(v, 6) for k, v in diffs.items()},
        tpe_proposals=tpe_counts,
        evolution_proposals=evo_counts,
        official_test_used=doc["provenance"]["official_test_used"],
    )


def reproduce(evidence_dir=EVIDENCE):
    verify_checksums(evidence_dir)
    a_doc = json.loads((evidence_dir / "experiment_a_replication.json").read_bytes())
    b0_doc = json.loads((evidence_dir / "experiment_b0.json").read_bytes())
    b1_doc = json.loads((evidence_dir / "experiment_b1.json").read_bytes())
    return dict(
        experiment_a_replication=reproduce_a(a_doc),
        experiment_b0=reproduce_b0(b0_doc),
        experiment_b1=reproduce_b1(b1_doc),
    )


if __name__ == "__main__":
    print(json.dumps(reproduce(), indent=2, sort_keys=True))
