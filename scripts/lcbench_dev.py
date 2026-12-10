"""Single authorized development pilot. No target selection or scoring switches."""
import hashlib
import json
import os
import platform
import resource
import sys
import time
from statistics import median

from prometheus import lcbench_transfer as lt


def seal(path, value):
    raw = lt.encoded(value)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Conflicting sealed replay")
        return
    temp = path.with_suffix(".partial")
    with temp.open("wb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp,path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def tariffs(tables):
    sources = list(tables.values())
    keys = sorted(sources[0])
    h = lt.prior(sources)
    values = {k:sources[0][k][1][3] for k in keys[:16]}
    ops = dict(order=lambda:lt.order(keys,"Fashion-MNIST",6900,"candidate"),
               select=lambda:lt.select(keys,0), prior=lambda:lt.prior(sources),
               placebo=lambda:lt.shuffle_prior(h,"Fashion-MNIST",6900),
               gate=lambda:lt.agreement(values,h), rank=lambda:lt.promote(values,None,8),
               blend=lambda:lt.promote(values,h,8))
    result = {}
    for name, op in ops.items():
        for _ in range(5):
            op()
        samples = []
        for _ in range(101):
            t = time.perf_counter_ns()
            op()
            samples.append(time.perf_counter_ns()-t)
        result[name] = median(samples)/1e9
    return result


def main():
    start = time.monotonic()
    resource.setrlimit(resource.RLIMIT_CPU,(3600,3600))
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    root = lt.ROOT/"experiments/lcbench-dev-069"
    root.mkdir(mode=0o700,exist_ok=False)
    tables = lt.development_tables(lt.ROOT/"datasets/lcbench/data_2k_lw.zip")
    manifest = hashlib.sha256(lt.MANIFEST.read_bytes()).hexdigest()
    protocol = hashlib.sha256((lt.ROOT/"docs/LCBENCH_069.md").read_bytes()).hexdigest()
    binding = dict(manifest=manifest, protocol=protocol, archive=lt.SPEC["archive_sha256"],
                   python=sys.version, kernel=platform.release(), affinity=cpu)
    price = tariffs(tables)
    seal(root/"tariffs.json",dict(**binding,seconds=price))
    costs = []
    for task in lt.SPEC["development"]:
        sources = {t:tables[t] for t in lt.SPEC["development"] if t != task}
        prior_start = time.perf_counter_ns()
        history = lt.prior(list(sources.values()))
        prior_seconds = (time.perf_counter_ns()-prior_start)/1e9
        prior_id = lt.digest(history)
        for policy in lt.POLICIES:
            args = task,6900,policy,tables[task],sources,price
            path = root/f"{task}-{policy}.json"
            try:
                trace = lt.replay(*args)
                trace_hash = lt.digest(trace)
                record = dict(trace=trace,sha256=trace_hash,prior=prior_id,tariffs=lt.digest(price),**binding)
                seal(path,record)
                if lt.replay(*args) != trace or json.loads(path.read_bytes()) != record:
                    raise ValueError("Replay divergence")
            except ValueError as exc:
                seal(root/"uncertifiable.json",dict(task=task,policy=policy,reason=str(exc),
                                                    prefix=getattr(exc,"partial_events",[])))
                raise
            costs.append(dict(task=task,policy=policy,budget=trace["budget"],training=trace["training"],
                              decisions=trace["decisions"], trace_sha256=trace_hash,
                              prior_build_seconds=prior_seconds))
    report = dict(**binding, tariffs_seconds=price,costs=costs,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),
                  allocated_bytes_before_report=sum(p.stat().st_blocks*512 for p in [root,*root.iterdir()]))
    seal(root/"pilot.json", report)
    print(json.dumps(dict(report, final_allocated_bytes=sum(
        p.stat().st_blocks * 512 for p in [root, *root.iterdir()]))))


if __name__ == "__main__":
    main()
