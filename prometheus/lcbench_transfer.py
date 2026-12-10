"""Development-only LCBench adapter and deterministic paid replay."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/lcbench_transfer_v1.json"
SPEC = json.loads(MANIFEST.read_bytes())
POLICIES = SPEC["policies"]
# Release requires separate engineering authorization. The pilot manifest is immutable.
CONFIRMATORY_RELEASED = False


def encoded(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(encoded(x)).hexdigest()


class Stream:
    """Walk archive object boundaries without decoding skipped values."""
    tokens = re.compile(rb'"(?:[^"\\]|\\.)*"|[{}\[\]]')

    def __init__(self, stream):
        self.stream = stream
        self.buf = b""

    def fill(self):
        chunk = self.stream.read(65536)
        if not chunk:
            raise ValueError("Unexpected end of LCBench member")
        self.buf += chunk

    def peek(self):
        while not self.buf.lstrip():
            self.fill()
        self.buf = self.buf.lstrip()
        return self.buf[:1]

    def take(self, expected):
        if self.peek() != expected:
            raise ValueError("Unexpected LCBench structure")
        self.buf = self.buf[1:]

    def keys(self):
        self.take(b"{")
        first = True
        while self.peek() != b"}":
            if not first:
                self.take(b",")
            first = False
            self.peek()
            while b":" not in self.buf:
                self.fill()
            raw, self.buf = self.buf.split(b":", 1)
            yield json.loads(raw)
        self.take(b"}")

    def record(self):
        # Each numeric configuration key maps to one bounded JSON object.
        if self.peek() != b"{":
            raise ValueError("Expected configuration record")
        pos = depth = 0
        while True:
            for match in self.tokens.finditer(self.buf, pos):
                # A string cut at a chunk boundary must be rescanned in full.
                gap = self.buf[pos:match.start()]
                if b'"' in gap:
                    break
                token = match[0]
                depth += int(token in (b"{", b"[")) - int(token in (b"}", b"]"))
                pos = match.end()
                if depth == 0:
                    raw, self.buf = self.buf[:pos], self.buf[pos:]
                    return raw
            if len(self.buf) > 2 << 20:
                raise ValueError("Oversized configuration record")
            self.fill()


def development_tables(path, *, target=None):
    requested = set(SPEC["development"])
    if target is not None:
        if not CONFIRMATORY_RELEASED or target not in SPEC["held_out"]:
            raise PermissionError("Held-out access disabled")
        requested.add(target)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SPEC["archive_sha256"]:
            raise ValueError("Archive identity mismatch")
    tables = {}
    with ZipFile(path) as archive, archive.open("data_2k_lw.json") as member:
        stream = Stream(member)
        for task in stream.keys():
            enabled = task in requested
            table = {}
            for _ in stream.keys():
                raw = stream.record()
                if enabled:
                    # Select only the three qualified fields of the hash-pinned layout.
                    def field(pattern):
                        match = re.search(pattern, raw)
                        if match is None:
                            raise ValueError("Missing benchmark field")
                        return json.loads(match[1])
                    key = digest(field(rb'"config"\s*:\s*(\{[^{}]*\})'))
                    times = field(rb'"time"\s*:\s*(\[[^\]]*\])')
                    scores = field(rb'"Train/val_accuracy"\s*:\s*(\[[^\]]*\])')
                    if len(scores) != 52 or len(times) != 52 or key in table:
                        raise ValueError("Invalid development curve or duplicate configuration")
                    table[key] = (array("d", times), array("d", (math.nan if v is None else v for v in scores)))
            if enabled:
                tables[task] = table
    if set(tables) != requested or any(
            len(t) != 2000 or t.keys() != next(iter(tables.values())).keys() for t in tables.values()):
        raise ValueError("Development configuration alignment failed")
    return tables


def midrank_numerators(values):
    ordered = sorted(values, key=values.get)
    result = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and values[ordered[j]] == values[ordered[i]]:
            j += 1
        for key in ordered[i:j]:
            result[key] = i+j-1
        i = j
    return result


def ranks(values):
    scale = 2 * max(1, len(values)-1)
    return {k: r/scale for k, r in midrank_numerators(values).items()}


def prior(sources):
    panels = []
    for table in sources:
        values = {k: v[1][50] for k,v in table.items()}
        if not all(map(math.isfinite, values.values())):
            raise ValueError("Invalid historical endpoint")
        panels.append(midrank_numerators(values))
    scale = 2 * max(1, len(panels[0])-1) * len(panels)
    return {k: sum(panel[k] for panel in panels)/scale for k in panels[0]}


def order(keys, task, seed, label):
    return sorted(keys, key=lambda k: (digest([task,seed,label,k]), k))


def shuffle_prior(history, task, seed):
    return dict(zip(order(history,task,seed,"placebo"), (history[k] for k in sorted(history)), strict=True))


def agreement(values, history):
    if len(values) != 16 or any(v is None for v in values.values()):
        return None, False
    a = midrank_numerators(values)
    b = midrank_numerators({k:history[k] for k in values})
    center = len(values)-1
    cross = sum((a[k]-center)*(b[k]-center) for k in values)
    squares = sum((v-center)**2 for v in a.values()) * sum((v-center)**2 for v in b.values())
    if not squares:
        return None, False
    # Compare before the square root rounds an exact threshold tie.
    num, den = SPEC["gate"]["threshold"].as_integer_ratio()
    return cross/math.sqrt(squares), cross >= 0 and (cross*den)**2 >= squares*num**2


def promote(values, history, count):
    valid = {k:v for k,v in values.items() if v is not None}
    # Both ranks share the same denominator. Integer sums preserve exact blend ties.
    p = midrank_numerators(valid)
    q = midrank_numerators({k:history[k] for k in valid}) if history is not None else p
    chosen = set(sorted(valid, key=lambda k: (-(p[k]+q[k]), k))[:count])
    return [k for k in values if k in chosen]


class Exhausted(Exception):
    pass


def select(candidates, index):
    return candidates[index]


class Oracle:
    def __init__(self, table, tariffs, anchors, record=None):
        self._table = table
        self.tariffs = tariffs
        self.last = {}
        self.events = []
        self.record = record
        self.training = self.decisions = 0.
        # Private escrow calculation. The policy cannot branch on anchor costs or scores.
        times = [table[k][0][50] for k in anchors]
        self.budget = 8 * sum(times)
        if not math.isfinite(self.budget) or self.budget <= 0 or any(t < 0 for t in times):
            raise ValueError("Invalid anchor scale")

    def charge(self, amount, event, training=False):
        # The previous event now includes its purchased score or gate decision.
        if self.record is not None and self.events:
            self.record(self.events[-1])
        left = max(0., self.budget - self.training - self.decisions)
        if not math.isfinite(amount) or amount < 0:
            raise ValueError("Invalid cost")
        paid = min(left, amount)
        if training:
            self.training += paid
        else:
            self.decisions += paid
        self.events.append(dict(event=event, paid=paid, censored=amount>left))
        if amount > left:
            raise Exhausted

    def buy(self, key, epoch):
        prev = self.last.get(key, 0)
        if epoch not in (3,9,27,50) or epoch <= prev:
            raise ValueError("Invalid purchase")
        times, scores = self._table[key]
        start = times[prev] if prev else 0.
        # Check only the segment actually requested.
        for t in times[prev+1:epoch+1]:
            if not math.isfinite(t) or t < start:
                raise ValueError("Invalid runtime")
            start = t
        self.charge(times[epoch] - (times[prev] if prev else 0.), ["buy",key,prev,epoch], True)
        score = scores[epoch]
        score = score if math.isfinite(score) else None
        self.events[-1]["score"] = score
        self.last[key] = epoch
        return score


def replay(task, seed, policy, table, sources, tariffs, *, record=None):
    development = task in SPEC["development"] and seed == SPEC["development_seed"]
    confirmatory = (CONFIRMATORY_RELEASED and task in SPEC["held_out"]
                    and seed in SPEC["paired_seeds"])
    if policy not in POLICIES or not (development or confirmatory):
        raise ValueError("Development replay only")
    if set(sources) != set(SPEC["development"])-{task}:
        raise ValueError("Invalid leave-one-development-task-out history")
    keys = order(table,task,seed,"candidate")
    oracle = Oracle(table, tariffs, keys[:3], record)
    run_policy(oracle,keys,task,seed,policy,list(sources.values()),tariffs)
    if record is not None:
        record(oracle.events[-1])
    return dict(task=task,seed=seed,policy=policy,budget=oracle.budget,training=oracle.training,
                decisions=oracle.decisions,events=oracle.events)


def run_policy(oracle, keys, task, seed, policy, sources, tariffs):
    def decision(name):
        oracle.charge(tariffs[name], ["decision",name])
    def purchase(candidates, index, epoch):
        decision("select")
        k = select(candidates,index)
        return k, oracle.buy(k,epoch)
    ready = False
    try:
        decision("order")
        for i in range(3):
            purchase(keys,i,50)
        ready = True
        history = None
        if policy in ("always","gated","placebo"):
            decision("prior")
            history = prior(sources)
        if policy == "placebo":
            decision("placebo")
            history = shuffle_prior(history,task,seed)
        if policy == "random":
            for i in range(3,len(keys)):
                purchase(keys,i,50)
        else:
            use = policy == "always"
            for base in range(3,len(keys)-15,16):
                cohort = keys[base:base+16]
                for epoch, count in ((3,8),(9,4),(27,2),(50,0)):
                    if not cohort:
                        break
                    values = {}
                    for i in range(len(cohort)):
                        k, value = purchase(cohort,i,epoch)
                        values[k] = value
                    if base == 3 and epoch == 3 and policy in ("placebo","gated"):
                        decision("gate")
                        rho, use = agreement(values,history)
                        oracle.events[-1]["open"] = use
                        oracle.events[-1]["rho"] = rho
                    if count:
                        decision("blend" if use else "rank")
                        cohort = promote(values, history if use else None, count)
    except Exhausted:
        if not ready:
            failure = ValueError("Anchor escrow exhausted")
            failure.partial_events = oracle.events.copy()
            raise failure
    except ValueError as exc:
        exc.partial_events = oracle.events
        raise
