"""One sequential, bounded Kaggle qualification. Run from the project root."""
import json
from pathlib import Path
import subprocess
import sys


STRATEGIES = ({"name": "random"}, {"name": "tpe", "startup_trials": 1},
              {"name": "evolution", "population_size": 1, "tournament_size": 1})


def specification(strategy):
    return dict(strategy=strategy, data_seed=17, metric="loss",
                space=dict(shape=[1, 28, 28], classes=10, families=["linear", "small_cnn"],
                           widths=[[4], [8]], hidden=[8, 16], max_parameters=100000),
                trainer=dict(dataset="a_quarter", device="cuda", download=False,
                             cpu_threads=1, num_workers=0, batch_size=64, max_seconds=180),
                plan=dict(search_seed=13, seeds=[3], validation_seeds=[9], epochs=1,
                          validation_epochs=4, trial_seconds=120, validation_trial_seconds=210,
                          candidate_limit=2, total_seconds=660, reserve_seconds=240,
                          storage_limit_bytes=2 << 30))


def verify(report, plan):
    rows = report["evaluations"]
    elapsed = report["phase_elapsed_ns"]
    limits = dict(search=plan["total_seconds"] - plan["reserve_seconds"],
                  validation=plan["reserve_seconds"])
    if (report["status"] != "CANDIDATE_LIMIT" or report["validation_mean"] is None
            or [r["phase"] for r in rows] != ["search", "search", "validation"]
            or len({r["candidate"] for r in rows[:2]}) != 2
            or any(r["outcome"]["state"] != "COMPLETE" or not r["outcome"]["evidence"]["checkpoint"]
                   for r in rows)
            or sum(elapsed.values()) != report["elapsed_ns"]
            or any(not 0 <= elapsed[p] <= seconds * 10**9 or
                   report["phase_remaining_ns"][p] != seconds * 10**9 - elapsed[p]
                   for p, seconds in limits.items())):
        raise RuntimeError("Incomplete qualification or inconsistent phase accounting")


def main(uuid):
    root = Path("experiments/r2-single-t4-qualification")
    root.mkdir(exist_ok=False)
    for strategy in STRATEGIES:
        name = strategy["name"]
        spec = specification(strategy)
        path = root / (name + ".json")
        path.write_text(json.dumps(spec))
        command = [sys.executable, "-B", "-m", "prometheus.search", str(path),
                   str(root / name), "--kaggle-gpu", uuid]
        def run(args, timeout):
            output = subprocess.check_output(args, text=True, timeout=timeout)
            return json.loads(output.splitlines()[-1])
        result = run(command, spec["plan"]["total_seconds"] + 10)
        verify(result, spec["plan"])
        if run(command + ["--resume"], 120) != result:
            raise RuntimeError("Terminal checkpoint or budget readback changed")
        print(name, "verified", result["phase_elapsed_ns"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
