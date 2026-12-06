"""Frozen Review 057 calibration on one qualified T4."""
import json
import random
from types import SimpleNamespace

from .calibration_scores import compare, passes
from .gpu_scope import clock, persist
from .memory.canonical import Record
from .memory.search_history import SearchHistory, SearchHold
from .search import admit_storage, controller_deadline, file_ceiling
from .search_space import Space
from .storage_budget import FILE_LIMIT, RECEIPT_BYTES, size

SEEDS = (71, 113)
CAP = 4 << 30
SECONDS = 5400
SPACE = Space((1, 28, 28), 10, ("linear", "small_cnn"), ((4,), (16,), (8,16), (16,32,64)),
              (16,64), 200000)


def schedule(keys):
    if len(set(keys)) != 9:
        raise ValueError("Expected nine distinct architectures")
    jobs = []
    for seed in SEEDS:
        block = [[phase, key, seed] for key in sorted(keys) for phase in ("search", "validation")]
        random.Random(7058 + seed).shuffle(block)
        jobs.extend(block)
    return jobs


def bounds(jobs, index, start):
    refs = sum(job[0] == "validation" for job in jobs[index+1:])
    # Reserve reference wall grants plus closeout time. Each scheduled job earns
    # 80 MiB of cumulative output capacity, leaving room for a full transient job grant.
    return start + (SECONDS - 15 - 180 * refs) * 10**9, (index + 1) * (80 << 20)


def decision(rows, keys):
    jobs = schedule(keys)
    if len(rows) not in (18, 36) or [r["job"] for r in rows] != jobs[:len(rows)]:
        raise ValueError("Incomplete or conflicting seed block")
    seeds = SEEDS[:len(rows)//18]
    panels = {(phase, seed): {key: r["accuracy"] for r in rows for p,key,s in [r["job"]]
                              if (p,s) == (phase,seed)} for phase in ("search","validation") for seed in seeds}
    comparisons = {f"{a}/{b}": compare(panels["search",a], panels["validation",b], 9)
                   for a in seeds for b in seeds}
    valid = all(passes(c, 0.8) for c in comparisons.values())
    stability = None
    if len(seeds) == 2:
        stability = compare(panels["validation",71], panels["validation",113], 9)
        valid &= passes(stability, 0.7)
    costs = {p: sum(r["elapsed_ns"] for r in rows if r["job"][0] == p) for p in ("search","validation")}
    speed = costs["validation"] / costs["search"]
    status = "REJECT" if not valid else "CONTINUE"
    if len(seeds) == 2:
        status = "ACCEPT" if valid and speed >= 1.5 else "REJECT"
    return dict(decision=status, comparisons=comparisons, reference_stability=stability,
                elapsed_by_fidelity_ns=costs, speedup=speed, rows=rows)


def run(uuid, resume=False):
    from .search_cuda import configure, EXPERIMENTS
    root = EXPERIMENTS / "experiment-b0"
    with file_ceiling(), SearchHistory.open(root, resume=resume) as ledger:
        campaign = ledger.campaign()
        start = campaign["start"]
        end = start + SECONDS * 10**9 if campaign["ended"] is None else clock() + 120 * 10**9
        try:
            with controller_deadline(end):
                configure(uuid)
                from .config import ExperimentConfig
                from .search_trainer import KaggleTrainerObjective
                cfg = ExperimentConfig(task="classification_accuracy", dataset="a_quarter", device="cuda",
                                       cpu_threads=1, num_workers=0, batch_size=64, learning_rate=.001)
                objective = KaggleTrainerObjective(cfg, 101, "accuracy")
                plan = dict(direction="max", epochs=1, validation_epochs=4, seeds=list(SEEDS),
                            validation_seeds=list(SEEDS), total_seconds=SECONDS, reserve_seconds=0,
                            trial_seconds=85, validation_trial_seconds=180, storage_limit_bytes=CAP)
                context = objective.contract(SPACE, SimpleNamespace(**plan))
                models = SPACE.candidates()
                jobs = schedule(models)
                ledger.bind(dict(version=1, b0=jobs, plan=plan, candidates=models, objective=context))
                prior = ledger.history()
                rows = []
                for index, job in enumerate(jobs):
                    phase, key, seed = job
                    epochs = 1 if phase == "search" else 4
                    evaluation = Record.make("b0-evaluation", [job, context, models[key], epochs]).digest
                    request = dict(root=str(root), phase=phase, candidate=models[key], seed=seed, epochs=epochs,
                                   evaluation=evaluation, context=context)
                    if index < len(prior):
                        row = prior[index]
                        if row["evaluation"] != evaluation or [row["phase"],row["candidate"],row["seed"]] != job:
                            raise SearchHold("HOLD: inconsistent B0 history")
                        request.update(token=row["token"], deadline=row["deadline"])
                        outcome = json.loads(row["outcome"])
                        if outcome["state"] != "COMPLETE":
                            raise SearchHold("HOLD: incomplete B0 outcome")
                        objective.verify(request, outcome)
                    else:
                        if campaign["state"] not in ("INITIALIZING","ACTIVE"):
                            raise SearchHold("HOLD: incomplete closed B0")
                        cutoff, ceiling = bounds(jobs, index, start)
                        grant = 85 if epochs == 1 else 180
                        deadline = clock() + grant * 10**9
                        if deadline > cutoff:
                            raise SearchHold("HOLD: protected reference deadline")
                        refs = sum(p == "validation" for p, _, _ in jobs[index+1:])
                        admit_storage(root, CAP, epochs, index+1, reserve=refs*(80 << 20))
                        token = ledger.issue(evaluation, phase, key, seed, deadline)
                        request.update(token=token, deadline=deadline)
                        try:
                            outcome = objective.supervise(request, deadline)
                            objective.verify(request, outcome)
                            if clock() > deadline or size(root)+(index+1)*RECEIPT_BYTES+FILE_LIMIT > ceiling:
                                raise SearchHold("HOLD: B0 evaluation exceeded grant")
                        except BaseException as exc:
                            ledger.tell(evaluation, token, dict(state="HOLD", detail=str(exc)[:500]))
                            raise
                        ledger.tell(evaluation, token, outcome)
                        row = ledger.history()[-1]
                    rows.append(dict(job=job, accuracy=outcome["score"], loss=outcome["evidence"]["loss"],
                                     checkpoint=outcome["evidence"]["checkpoint"],
                                     started_ns=row["started"], finished_ns=row["finished"],
                                     elapsed_ns=row["finished"]-row["started"]))
                    if len(rows) in (18,36):
                        result = decision(rows, models)
                        if result["decision"] != "CONTINUE":
                            if len(prior) > len(rows):
                                raise SearchHold("HOLD: evidence after terminal decision")
                            result.update(candidates=models, splits=context["seeds"], schedule=jobs,
                                          objective="maximize final validation accuracy", plan=plan,
                                          campaign_start_ns=start, deadline_ns=start+SECONDS*10**9)
                            if campaign["ended"] is not None and campaign["state"] != result["decision"]:
                                raise SearchHold("HOLD: terminal decision differs from verified evidence")
                            ledger.stop(result["decision"])
                            summary = root / "summary.json"
                            if summary.exists():
                                if summary.is_symlink() or summary.read_bytes() != json.dumps(
                                        result, sort_keys=True, allow_nan=False).encode():
                                    raise SearchHold("HOLD: conflicting B0 summary")
                            else:
                                persist(summary, result)
                            return result
        except TimeoutError:
            if campaign["ended"] is None:
                ledger.stop("HOLD")
            raise
        except (SearchHold, OSError, ValueError):
            ledger.stop("HOLD")
            raise


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu_uuid")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(run(args.gpu_uuid, args.resume)["decision"])
