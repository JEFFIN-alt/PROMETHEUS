"""Single-owner, local R2 proposal ledger. Existing trainer stores remain independent."""
from contextlib import contextmanager, closing
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from statistics import mean
from uuid import uuid4

from ..config import PROJECT_ROOT
from ..gpu_scope import boot, clock
from ..retirement import guard
from .canonical import canonical
from .database import safe_path


class SearchHold(RuntimeError):
    pass


class SearchHistory:
    @classmethod
    @contextmanager
    def open(cls, root, *, resume=False, started=None, defer_receipts=False):
        start = clock() if started is None else started
        if not 0 < start <= clock():
            raise ValueError("Invalid search start clock")
        root = Path(root).absolute()
        directory = PROJECT_ROOT / "experiments"
        guard(directory, root)
        if root.resolve() != root or directory not in root.parents:
            raise ValueError("Search requires a canonical experiments subdirectory")
        if not resume:
            root.mkdir(mode=0o700, exist_ok=False)
        fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = safe_path(root / "search.sqlite3")
            if path.is_symlink() or (not resume and any(root.iterdir())):
                raise SearchHold("HOLD: unexpected search store")
            mode = "rw" if resume else "rwc"
            with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db:
                db.row_factory = sqlite3.Row
                if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                    raise SearchHold("HOLD: unexpected search journal mode")
                db.execute("PRAGMA synchronous=EXTRA")
                if not resume:
                    db.executescript("""
                        CREATE TABLE campaign(id INTEGER PRIMARY KEY CHECK(id=1), boot TEXT NOT NULL,
                            start INTEGER NOT NULL, spec BLOB, state TEXT NOT NULL, ended INTEGER,
                            issued INTEGER NOT NULL, receipts INTEGER NOT NULL, chain TEXT NOT NULL,
                            binding TEXT, generations INTEGER NOT NULL DEFAULT 0,
                            validation_start INTEGER, phase_receipt TEXT);
                        CREATE TABLE generation_intents(position INTEGER PRIMARY KEY, token TEXT UNIQUE NOT NULL,
                            started INTEGER NOT NULL, deadline INTEGER NOT NULL, finished INTEGER,
                            candidate TEXT UNIQUE, receipt TEXT, reviewed INTEGER, elapsed_to_review INTEGER,
                            tell_started INTEGER, tell_finished INTEGER, sampler_trace TEXT);
                        CREATE UNIQUE INDEX single_ask ON generation_intents((1)) WHERE finished IS NULL;
                        CREATE TABLE proposals(seq INTEGER PRIMARY KEY, evaluation TEXT UNIQUE NOT NULL,
                            token TEXT UNIQUE NOT NULL, phase TEXT NOT NULL CHECK(phase IN ('search','validation')),
                            candidate TEXT NOT NULL,
                            seed INTEGER NOT NULL, started INTEGER NOT NULL, deadline INTEGER NOT NULL,
                            finished INTEGER, outcome BLOB, reviewed INTEGER, elapsed_to_review INTEGER,
                            UNIQUE(phase,candidate,seed));
                        CREATE UNIQUE INDEX single_dispatch ON proposals((1)) WHERE outcome IS NULL;
                    """)
                    with db:
                        db.execute("INSERT INTO campaign(id,boot,start,state,issued,receipts,chain) VALUES(1,?,?,'INITIALIZING',0,0,'')",
                                   (boot(), start))
                    os.fsync(fd)
                history = cls(db)
                if not defer_receipts:
                    history.check_database()
                row = history.campaign()
                if row["state"] in ("INITIALIZING", "ACTIVE") and row["ended"] is not None:
                    raise SearchHold("HOLD: inconsistent campaign completion")
                if row["ended"] is None and (row["boot"] != boot() or not 0 < row["start"] <= clock()):
                    raise SearchHold("HOLD: incompatible budget clock")
                if resume and row["state"] == "ACTIVE" and "generations" not in row.keys():
                    raise SearchHold("HOLD: legacy active search has no proposal-intent evidence")
                if resume and "generations" in row.keys() and db.execute(
                        """SELECT 1 FROM generation_intents WHERE finished IS NULL
                        OR (tell_started IS NOT NULL AND tell_finished IS NULL)""").fetchone():
                    with db:
                        observed = clock()
                        db.execute("""UPDATE generation_intents
                                   SET reviewed=?,elapsed_to_review=?-coalesce(tell_started,started)
                                   WHERE reviewed IS NULL AND (finished IS NULL OR
                                       (tell_started IS NOT NULL AND tell_finished IS NULL))""", (observed, observed))
                        db.execute("UPDATE campaign SET state='HOLD' WHERE id=1")
                    raise SearchHold("HOLD: unresolved strategy operation; inspect its durable token")
                if resume and not defer_receipts:
                    history.check_receipts()
                if resume and (row["state"] in ("INITIALIZING", "HOLD") or history.pending()):
                    with db:
                        if "generations" in row.keys():
                            observed = clock()
                            db.execute("""UPDATE proposals SET reviewed=?,elapsed_to_review=?-started
                                       WHERE outcome IS NULL AND reviewed IS NULL""", (observed, observed))
                        db.execute("UPDATE campaign SET state='HOLD' WHERE id=1")
                    raise SearchHold("HOLD: unresolved search dispatch or initialization")
                yield history
        finally:
            os.close(fd)

    def __init__(self, db):
        self.db = db

    def campaign(self):
        row = self.db.execute("SELECT * FROM campaign WHERE id=1").fetchone()
        if row is None:
            raise SearchHold("HOLD: missing campaign")
        return row

    def check_database(self):
        if self.db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SearchHold("HOLD: search ledger integrity")

    def pending(self):
        return self.db.execute("SELECT 1 FROM proposals WHERE outcome IS NULL").fetchone()

    def bind(self, spec):
        raw = canonical(spec)
        row = self.campaign()
        binding = hashlib.sha256(canonical([row["boot"], row["start"], spec])).hexdigest()
        if row["state"] == "INITIALIZING":
            with self.db:
                self.db.execute("UPDATE campaign SET spec=?,binding=?,state='ACTIVE' WHERE id=1", (raw, binding))
                if "phase_budget" in spec:
                    self.db.execute("UPDATE campaign SET phase_receipt=? WHERE id=1",
                                    (self.phase_digest(binding, None),))
        elif row["spec"] != raw or row["binding"] != binding:
            raise SearchHold("HOLD: frozen search specification differs")

    @staticmethod
    def phase_digest(binding, started):
        return hashlib.sha256(canonical([binding, "validation", started])).hexdigest()

    @classmethod
    def validation_start(cls, row):
        started = row["validation_start"]
        if row["phase_receipt"] != cls.phase_digest(row["binding"], started):
            raise SearchHold("HOLD: damaged phase budget receipt")
        return started

    def enter_validation(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.campaign()
            previous = self.validation_start(row)
            if row["state"] != "ACTIVE" or self.pending():
                raise SearchHold("HOLD: validation transition unavailable")
            if previous is not None:
                return previous
            started = clock()
            self.db.execute("UPDATE campaign SET validation_start=?,phase_receipt=? WHERE id=1",
                            (started, self.phase_digest(row["binding"], started)))
            return started

    @classmethod
    def check_phase(cls, row, spec, phase, deadline):
        if "phase_budget" not in spec:
            return
        plan = spec["plan"]
        switched = cls.validation_start(row)
        end = row["start"] + plan["total_seconds"] * 10**9
        reserve = plan["reserve_seconds"] * 10**9
        if (phase == "validation") != (switched is not None):
            raise SearchHold("HOLD: dispatch outside active budget phase")
        cutoff = min(end, switched + reserve) if switched is not None else end - reserve
        if deadline > cutoff:
            raise SearchHold("HOLD: grant exceeds phase budget")

    def history(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM proposals ORDER BY seq")]

    @staticmethod
    def receipt(chain, row):
        fields = dict(row)
        fields["outcome"] = json.loads(fields["outcome"])
        return hashlib.sha256(canonical([chain, fields])).hexdigest()

    def check_receipts(self):
        chain, count = "", 0
        rows = self.history()
        for row in rows:
            if row["outcome"] is not None:
                chain = self.receipt(chain, row)
                count += 1
        campaign = self.campaign()
        if (chain, count, len(rows)) != (campaign["chain"], campaign["receipts"], campaign["issued"]):
            raise SearchHold("HOLD: search outcome receipt mismatch")
        if "generations" in campaign.keys():
            intents = self.generations()
            if len(intents) != campaign["generations"]:
                raise SearchHold("HOLD: missing proposal generation")
            for position, row in enumerate(intents):
                if (row["position"] != position or row["finished"] is None
                        or row["receipt"] != self.generation_receipt(row)):
                    raise SearchHold("HOLD: unresolved or damaged proposal generation")
        if campaign["spec"] is not None and "phase_budget" in json.loads(campaign["spec"]):
            self.validation_start(campaign)

    def generations(self):
        return list(self.db.execute("SELECT * FROM generation_intents ORDER BY position"))

    @staticmethod
    def generation_receipt(row):
        fields = [row[k] for k in (
            "position", "token", "started", "deadline", "finished", "candidate",
            "tell_started", "tell_finished")]
        if "sampler_trace" in row.keys() and row["sampler_trace"] is not None:
            fields.append(json.loads(row["sampler_trace"]))
        return hashlib.sha256(canonical(fields)).hexdigest()

    def begin_ask(self, position, deadline):
        token = uuid4().hex
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.campaign()
            now = clock()
            self.check_phase(row, json.loads(row["spec"]), "search", deadline)
            if (row["state"] != "ACTIVE" or position != row["generations"] or
                    self.pending() or now >= deadline):
                raise SearchHold("HOLD: proposal generation not admitted")
            self.db.execute("INSERT INTO generation_intents(position,token,started,deadline) VALUES(?,?,?,?)",
                            (position, token, now, deadline))
            self.db.execute("UPDATE campaign SET generations=generations+1 WHERE id=1")
        return token

    def finish_ask(self, token, candidate, sampler_trace=None):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            now = clock()
            updated = self.db.execute("""UPDATE generation_intents SET candidate=?,finished=?
                WHERE token=? AND finished IS NULL AND deadline>=?""", (candidate, now, token, now))
            if updated.rowcount != 1:
                raise SearchHold("HOLD: expired or stale proposal intent")
            if sampler_trace is not None:
                self.db.execute("UPDATE generation_intents SET sampler_trace=? WHERE token=?",
                                (canonical(sampler_trace).decode("utf8"), token))
            row = self.db.execute("SELECT * FROM generation_intents WHERE token=?", (token,)).fetchone()
            self.db.execute("UPDATE generation_intents SET receipt=? WHERE token=?",
                            (self.generation_receipt(row), token))

    def external_tell(self, token, *, complete):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if complete:
                updated = self.db.execute("""UPDATE generation_intents SET tell_finished=?
                    WHERE token=? AND tell_started IS NOT NULL AND tell_finished IS NULL""", (clock(), token))
            else:
                updated = self.db.execute("""UPDATE generation_intents SET tell_started=?
                    WHERE token=? AND finished IS NOT NULL AND tell_started IS NULL""", (clock(), token))
            if updated.rowcount != 1:
                raise SearchHold("HOLD: conflicting strategy acknowledgement")
            row = self.db.execute("SELECT * FROM generation_intents WHERE token=?", (token,)).fetchone()
            self.db.execute("UPDATE generation_intents SET receipt=? WHERE token=?",
                            (self.generation_receipt(row), token))

    def issue(self, evaluation, phase, candidate, seed, deadline):
        token = uuid4().hex
        now = clock()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            campaign = self.campaign()
            if campaign["state"] != "ACTIVE" or self.pending():
                raise SearchHold("HOLD: search cannot dispatch")
            self.check_phase(campaign, json.loads(campaign["spec"]), phase, deadline)
            if json.loads(campaign["spec"]).get("version") == 2:
                approved = self.db.execute("""SELECT 1 FROM generation_intents
                    WHERE candidate=? AND finished IS NOT NULL AND receipt IS NOT NULL""",
                                           (candidate,)).fetchone()
                if approved is None:
                    raise SearchHold("HOLD: dispatch has no resolved proposal")
            if clock() >= deadline:
                raise TimeoutError("Dispatch deadline elapsed")
            self.db.execute("""INSERT INTO proposals(evaluation,token,phase,candidate,seed,started,deadline)
                            VALUES(?,?,?,?,?,?,?)""", (evaluation, token, phase, candidate, seed, now, deadline))
            self.db.execute("UPDATE campaign SET issued=issued+1 WHERE id=1")
        return token

    def tell(self, evaluation, token, outcome):
        state = outcome.get("state")
        if state == "COMPLETE":
            if (set(outcome) != {"state", "score", "evidence"} or
                    type(outcome["score"]) not in (float, int) or not math.isfinite(outcome["score"])
                    or not isinstance(outcome["evidence"], dict)):
                raise ValueError("Invalid completed outcome")
        elif (state not in ("FAILED", "HOLD") or set(outcome) != {"state", "detail"}
                or not isinstance(outcome["detail"], str)):
            raise ValueError("Invalid terminal outcome")
        raw = canonical(outcome)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT * FROM proposals WHERE evaluation=? AND token=?",
                                  (evaluation, token)).fetchone()
            if row is None or (row["outcome"] is not None and row["outcome"] != raw):
                raise SearchHold("HOLD: conflicting outcome or stale proposal token")
            if row["outcome"] is None:
                if self.campaign()["state"] != "ACTIVE":
                    raise SearchHold("HOLD: campaign closed")
                self.db.execute("UPDATE proposals SET finished=?,outcome=? WHERE seq=?",
                                (clock(), raw, row["seq"]))
                written = self.db.execute("SELECT * FROM proposals WHERE seq=?", (row["seq"],)).fetchone()
                chain = self.receipt(self.campaign()["chain"], written)
                self.db.execute("UPDATE campaign SET receipts=receipts+1,chain=? WHERE id=1", (chain,))
                if outcome["state"] == "HOLD":
                    self.db.execute("UPDATE campaign SET state='HOLD' WHERE id=1")

    def stop(self, reason):
        with self.db:
            if reason == "HOLD":
                self.db.execute("UPDATE campaign SET state='HOLD' WHERE id=1")
            else:
                self.db.execute("UPDATE campaign SET state=?,ended=? WHERE id=1 AND state='ACTIVE'",
                                (reason, clock()))

    def summary(self):
        campaign = self.campaign()
        plan = json.loads(campaign["spec"])["plan"]
        rows = self.history()
        elapsed = (campaign["ended"] or clock()) - campaign["start"]
        costs = {"search": 0, "validation": 0}
        validated = []
        incumbent = None
        finalists = plan.get("finalists", 1)
        confirm_seed = plan["validation_seeds"][1] if finalists == 2 else None
        for row in rows:
            del row["token"]
            if row["outcome"] is not None:
                row["outcome"] = json.loads(row["outcome"])
                costs[row["phase"]] += row["finished"] - row["started"]
                if row["phase"] == "validation":
                    if finalists == 1:
                        incumbent = row["candidate"]
                        if row["outcome"]["state"] == "COMPLETE":
                            validated.append(row["outcome"]["score"])
                    elif row["seed"] == confirm_seed:
                        incumbent = row["candidate"]
                        if row["outcome"]["state"] == "COMPLETE":
                            validated.append(row["outcome"]["score"])
        expected_val = 1 if finalists == 2 else len(plan["validation_seeds"])
        validation_mean = mean(validated) if len(validated) == expected_val else None
        phases = {}
        if finalists == 2:
            methods = []
            for intent in self.generations():
                if intent["candidate"] is None:
                    continue
                trace = json.loads(intent["sampler_trace"]) if intent["sampler_trace"] else []
                last = trace[-1] if trace else {}
                methods.append(dict(candidate=intent["candidate"], method=last.get("method", "random"),
                                    completed_before_ask=last.get("completed_before_ask")))
            phases["proposal_methods"] = methods
        if "phase_budget" in json.loads(campaign["spec"]):
            switched = self.validation_start(campaign)
            search_time = elapsed if switched is None else switched - campaign["start"]
            search_budget = (plan["total_seconds"] - plan["reserve_seconds"]) * 10**9
            reserve = plan["reserve_seconds"] * 10**9
            validation_time = elapsed - search_time
            validation_budget = min(reserve, max(0, plan["total_seconds"] * 10**9 - search_time))
            phases["phase_elapsed_ns"] = dict(search=search_time, validation=validation_time)
            phases["phase_remaining_ns"] = dict(search=max(0, search_budget - search_time),
                                                validation=max(0, validation_budget - validation_time))
        return dict(**phases, status=campaign["state"], elapsed_ns=elapsed, evaluation_ns=costs,
                    controller_and_idle_ns=elapsed-sum(costs.values()),
                    remaining_ns=max(0, plan["total_seconds"] * 10**9 - elapsed),
                    incumbent=incumbent, validation_mean=validation_mean, evaluations=rows)
