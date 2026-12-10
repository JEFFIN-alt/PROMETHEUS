"""Post-seal arithmetic. This module has no dataset reader or policy interface."""
import math
import random
from statistics import mean

from .lcbench_transfer import POLICIES, SPEC, digest


TARIFF_RECEIPT_SHA256 = "866492eaea21cb33da882d5e2832edfb0db53337e85008eb1724a56015e8c336"


def verify_ledger(trace, tariffs=None):
    """Check paid events without access to endpoints or unpublished benchmark costs."""
    budget = trace["budget"]
    if type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("Invalid sealed budget")
    training = decisions = 0.
    anchors = []
    previous = {}
    events = trace["events"]
    for i, item in enumerate(events):
        event = item["event"]
        paid = item["paid"]
        censored = item["censored"]
        left = max(0., budget - training - decisions)
        if type(paid) not in (int, float) or not math.isfinite(paid) or not 0 <= paid <= left or type(censored) is not bool:
            raise ValueError("Invalid sealed charge")
        if censored and (i != len(events)-1 or paid != left or "score" in item):
            raise ValueError("Invalid censored event")
        if i == 0 and event != ["decision", "order"]:
            raise ValueError("Missing order charge")
        if 1 <= i <= 6 and i % 2 and event != ["decision", "select"]:
            raise ValueError("Missing anchor selection")
        if event[0] == "decision":
            if len(event) != 2 or event[1] not in SPEC["tariff_operations"] or "score" in item:
                raise ValueError("Invalid decision")
            if i in (2, 4, 6):
                raise ValueError("Missing anchor purchase")
            if tariffs is not None:
                price = tariffs[event[1]]
                if paid != min(price, left) or censored != (price > left):
                    raise ValueError("Decision differs from frozen tariff")
            decisions += paid
        elif event[0] == "buy":
            if len(event) != 4 or i == 0 or events[i-1]["event"] != ["decision", "select"]:
                raise ValueError("Unselected purchase")
            _, key, old, new = event
            if previous.get(key, 0) != old or new not in SPEC["rungs"] or new <= old:
                raise ValueError("Invalid continuation")
            if not censored:
                value = item["score"]
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                    raise ValueError("Malformed observed score")
                previous[key] = new
                if i in (2, 4, 6):
                    if old != 0 or new != 50:
                        raise ValueError("Invalid anchor purchase")
                    anchors.append((key, paid, value))
            training += paid
        else:
            raise ValueError("Unknown sealed event")
    if len(anchors) != 3 or budget != 8 * sum(a[1] for a in anchors):
        raise ValueError("Invalid paid anchor scale")
    if (type(trace["training"]) not in (int, float) or type(trace["decisions"]) not in (int, float)
            or training != trace["training"] or decisions != trace["decisions"]):
        raise ValueError("Training or decision subtotal mismatch")
    if tariffs is not None and not events[-1]["censored"]:
        # Exhaustion before budget censorship requires processing every complete cohort.
        expected = 2000 if trace["policy"] == "random" else 3 + 16 * ((2000 - 3) // 16)
        if len(previous) != expected:
            raise ValueError("Incomplete policy trace")
    return anchors


def score(trace, expected_hash, endpoints):
    if digest(trace) != expected_hash:
        raise ValueError("Trace digest mismatch")
    verify_ledger(trace)
    valid = [x for x in endpoints if x is not None and math.isfinite(x)]
    if not valid:
        raise ValueError("Undefined normalization")
    low, high = min(valid), max(valid)
    budget = trace["budget"]
    elapsed = area = 0.
    regret = 1.
    updates = [(0., regret)]
    for item in trace["events"]:
        cost = item["paid"]
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("Invalid trace cost")
        area += regret*cost
        elapsed += cost
        event = item["event"]
        if event[0] == "buy" and event[-1] == 50 and not item["censored"] and item["score"] is not None:
            val = item["score"]
            if not low <= val <= high:
                raise ValueError("Endpoint outside scoring range")
            regret = min(regret, (high-val)/(high-low) if high>low else 0.)
            updates.append((elapsed,regret))
    if budget <= 0 or elapsed > budget + 1e-7 or not math.isclose(
            elapsed,trace["training"]+trace["decisions"],abs_tol=1e-7):
        raise ValueError("Inconsistent sealed costs")
    def at(fraction):
        return regret if fraction == 1 else min(r for t,r in updates if t <= budget*fraction)
    gates = [e for e in trace["events"] if "open" in e]
    return dict(regret=regret, anytime=[at(f) for f in SPEC["anytime_fractions"]],
                integral=(area+max(0,budget-elapsed)*regret)/budget,
                gate=gates[0]["open"] if gates else None, rho=gates[0]["rho"] if gates else None,
                decision_share=trace["decisions"]/elapsed if elapsed else 0.,
                full_purchases=sum(e["event"][0]=="buy" and e["event"][-1]==50 and not e["censored"]
                                   for e in trace["events"]))


def _score_grid(load_trace, seals, load_endpoints, *, tariff_receipt=None):
    """Arithmetic preflight after lcbench_grid.score_completed verifies the durable seal."""
    grid = [(t,s,p) for t in SPEC["held_out"] for s in SPEC["paired_seeds"] for p in POLICIES]
    if set(seals) != set(grid):
        raise ValueError("Incomplete seal set")
    if digest(tariff_receipt) != TARIFF_RECEIPT_SHA256:
        raise ValueError("Unverified frozen tariff receipt")
    paired = {}
    for key in grid:
        trace = load_trace(key)
        if (tuple(trace[field] for field in ("task","seed","policy")) != key
                or digest(trace) != seals[key]):
            raise ValueError("Invalid sealed grid")
        anchors = verify_ledger(trace, tariff_receipt["seconds"])
        if paired.setdefault(key[:2], anchors) != anchors:
            raise ValueError("Inconsistent paired anchors")
    results = {}
    for task in SPEC["held_out"]:
        endpoints = load_endpoints(task)
        if not isinstance(endpoints, dict) or len(endpoints) != 2000:
            raise ValueError("Incomplete normalization panel")
        for seed in SPEC["paired_seeds"]:
            for policy in POLICIES:
                key = task,seed,policy
                trace = load_trace(key)
                if digest(trace) != seals[key]:
                    raise ValueError("Trace changed after preflight")
                for item in trace["events"]:
                    event = item["event"]
                    if event[0] == "buy" and event[-1] == 50 and not item["censored"]:
                        endpoint = endpoints[event[1]]
                        expected = endpoint if endpoint is not None and math.isfinite(endpoint) else None
                        if item["score"] != expected:
                            raise ValueError("Purchased endpoint differs from benchmark")
                results[key] = score(trace,seals[key],endpoints.values())
    return results, analyze({k:v["regret"] for k,v in results.items()})


def analyze(scores):
    """Input keyed by (target, paired seed, policy), populated only after sealing all traces."""
    tasks, seeds = SPEC["held_out"], SPEC["paired_seeds"]
    if set(scores) != {(t,s,p) for t in tasks for s in seeds for p in POLICIES}:
        raise ValueError("Incomplete paired comparison")
    if any(not 0 <= x <= 1 for x in scores.values()):
        raise ValueError("Invalid normalized regret")
    effects = {p: [mean(scores[t,s,p]-scores[t,s,"gated"] for s in seeds)
                   for t in tasks] for p in POLICIES if p != "gated"}
    rng = random.Random(6969)
    draws = {p: [] for p in effects}
    for _ in range(20000):
        indices = rng.choices(range(len(tasks)), k=len(tasks))
        for p, values in effects.items():
            draws[p].append(sum(values[i] for i in indices)/len(tasks))
    def quantile(ordered,q):
        x = (len(ordered)-1)*q
        i = int(x)
        return ordered[i]+(x-i)*(ordered[i+1]-ordered[i])
    summary = {}
    for p, values in effects.items():
        ordered = sorted(draws[p])
        summary[p] = dict(mean=mean(values), ci=[quantile(ordered,q) for q in (.025,.975)],
                          task_effects=dict(zip(tasks,values)))
    harmed = sum(d < -.02 for d in effects["halving"])
    primary = summary["halving"]
    go = primary["mean"] >= .02 and primary["ci"][0] > 0 and harmed <= 5
    return dict(contrasts=summary,harmed=harmed,go=go,
                gating_supported=go and all(summary[p]["ci"][0]>0 for p in ("always","placebo")))
