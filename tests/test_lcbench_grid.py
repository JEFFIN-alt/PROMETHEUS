"""Private synthetic grids only. No benchmark files or real targets are opened."""
from contextlib import closing
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
from unittest.mock import patch

import pytest

from prometheus import lcbench_grid as grid
from prometheus import lcbench_scoring as scoring
from prometheus import lcbench_transfer as lt


def receipt():
    return {"archive": lt.digest("synthetic-v1"), "seconds": dict.fromkeys(
        lt.SPEC["tariff_operations"], .001)}


def execute_fixture(root, *, kill=None, progress=lambda n,total: None):
    table = {str(i): (range(52), [float(i)]*52) for i in range(130)}
    tasks = ["synthetic", "source1", "source2", "source3", "source4"]
    sources = {task:table for task in tasks[1:]}
    def evaluate(key, record):
        count = 0
        def log(event):
            nonlocal count
            record(event)
            count += 1
            if kill == (key[2], count):
                os._exit(79)
        return lt.replay(*key, table, sources, receipt()["seconds"], record=log)
    with patch.dict(lt.SPEC, {"development":tasks}):
        grid.execute(root, "synthetic", receipt(), evaluate, progress)


def fast_table(count=20, task="synthetic", seed=6900):
    # Three cheap anchors (budget=24) followed by costlier candidates exhaust cleanly in ~15 events/arm.
    keys = lt.order([str(i) for i in range(count)], task, seed, "candidate")
    anchor_times = [0.0] + [0.02 * e for e in range(1, 51)] + [1.0]
    heavy_times = [float(e) for e in range(52)]
    return {k: (anchor_times if k in keys[:3] else heavy_times, [float(i)] * 52) for i, k in enumerate(keys)}


def fast_execute(root, *, table=None, evaluate_wrap=None, progress=lambda n, total: None):
    tbl = fast_table() if table is None else table
    tasks = ["synthetic", "source1", "source2", "source3", "source4"]
    sources = {task: tbl for task in tasks[1:]}
    def evaluate(key, record):
        if evaluate_wrap is not None:
            return evaluate_wrap(key, record, tbl, sources)
        return lt.replay(*key, tbl, sources, receipt()["seconds"], record=record)
    with patch.dict(lt.SPEC, {"development": tasks}):
        grid.execute(root, "synthetic", receipt(), evaluate, progress)


def contents(root):
    with closing(sqlite3.connect(root/"grid.sqlite")) as db:
        return (db.execute("SELECT * FROM arms ORDER BY id").fetchall(),
                db.execute("SELECT * FROM events ORDER BY arm,seq").fetchall(),
                db.execute("SELECT value FROM meta WHERE name='complete'").fetchone())


def interrupt(root):
    process = multiprocessing.get_context("spawn").Process(
        target=execute_fixture, args=(root,), kwargs={"kill":("halving",13)})
    process.start()
    process.join(30)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Synthetic interruption timed out")
    assert process.exitcode == 79


def test_process_exit_preserves_prefix_and_all_seals(tmp_path):
    root = tmp_path/"interrupted"
    interrupt(root)
    arms, events, complete = contents(root)
    assert len(arms) == 1 and complete is None
    assert sum(arm == 1 for arm, _, _ in events) == 13
    progress = []
    execute_fixture(root, progress=lambda n,total: progress.append((n,total)))
    assert progress[-1] == (5,5) and all(type(n) is int for pair in progress for n in pair)
    recovered = contents(root)
    assert recovered[0][:1] == arms and recovered[1][:len(events)] == events
    execute_fixture(tmp_path/"uninterrupted")
    assert recovered == contents(tmp_path/"uninterrupted")
    grid.execute(root, "synthetic", receipt(), lambda *_: pytest.fail("Repeat dispatch"), lambda *_: None)
    assert contents(root) == recovered


def test_interrupted_prefix_divergence_persists_hold(tmp_path):
    root = tmp_path/"interrupted"
    interrupt(root)
    with closing(sqlite3.connect(root/"grid.sqlite")) as db:
        db.execute("UPDATE events SET data=? WHERE arm=1 AND seq=12", (b"{}",))
        db.commit()
    before = contents(root)
    with pytest.raises(ValueError, match="HOLD"):
        execute_fixture(root)
    assert contents(root) == before
    with pytest.raises(ValueError, match="HOLD"):
        execute_fixture(root)


def test_binding_change_prevents_dispatch(tmp_path):
    root = tmp_path/"bound"
    execute_fixture(root)
    changed = receipt()
    changed["seconds"]["select"] *= 2
    with pytest.raises(ValueError, match="binding"):
        grid.execute(root, "synthetic", changed, lambda *_: pytest.fail(), lambda *_: None)


def test_scoring_requires_durable_final_seal_even_after_last_arm(tmp_path, monkeypatch):
    root = tmp_path/"before-seal"
    def stop(n,total):
        if n == total:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        execute_fixture(root, progress=stop)
    assert len(contents(root)[0]) == 5 and contents(root)[2] is None
    keys = grid.schedule("synthetic")
    binding = grid.identity("synthetic", receipt(), keys)
    monkeypatch.setattr(grid, "schedule", lambda _: keys)
    monkeypatch.setattr(grid, "identity", lambda *_: binding)
    with pytest.raises(ValueError, match="Entire sealed grid"):
        grid.score_completed(root, receipt(), lambda _: pytest.fail("Premature scoring"))
    grid.execute(root, "synthetic", receipt(), lambda *_: pytest.fail("Repeat dispatch"), lambda *_: None)
    assert contents(root)[2] is not None


def test_held_out_disabled_before_any_input_or_output(tmp_path):
    root = tmp_path/"forbidden"
    with pytest.raises(PermissionError):
        grid.execute(root, "confirmatory", {}, lambda *_: pytest.fail(), lambda *_: None)
    with pytest.raises(PermissionError):
        grid.score_completed(root, {}, lambda *_: pytest.fail())
    with pytest.raises(PermissionError):
        lt.development_tables(root, target=lt.SPEC["held_out"][0])
    assert not root.exists()


def test_partial_resume_skips_sealed_arms_and_blocks_concurrent_lock(tmp_path):
    root = tmp_path / "resume"
    seen = []
    def stop_at_second(key, record, tbl, sources):
        seen.append(key)
        if len(seen) == 2:
            trace = lt.replay(*key, tbl, sources, receipt()["seconds"], record=record)
            raise InterruptedError("stop before sealing second arm")
        return lt.replay(*key, tbl, sources, receipt()["seconds"], record=record)

    with pytest.raises(InterruptedError):
        fast_execute(root, evaluate_wrap=stop_at_second)
    arms, events_before, complete = contents(root)
    assert len(arms) == 1 and complete is None
    arm1_events_before = sum(arm == 1 for arm, _, _ in events_before)
    assert arm1_events_before > 0

    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            fast_execute(root)
    finally:
        os.close(fd)

    resumed_calls = []
    def track(key, record, tbl, sources):
        resumed_calls.append(key)
        return lt.replay(*key, tbl, sources, receipt()["seconds"], record=record)

    fast_execute(root, evaluate_wrap=track)
    assert ("synthetic", 6900, "random") not in resumed_calls
    assert resumed_calls[0] == ("synthetic", 6900, "halving")
    arms_after, events_after, complete_after = contents(root)
    assert len(arms_after) == 5 and complete_after is not None
    # Verify no duplicate event sequences were written during recovery of arm 1.
    arm1_seqs = [seq for arm, seq, _ in events_after if arm == 1]
    assert arm1_seqs == list(range(len(arm1_seqs))) and len(arm1_seqs) == arm1_events_before


def test_nondeterministic_replay_mismatch_and_paired_anchor_mismatch_hold(tmp_path):
    root = tmp_path / "nondet"
    def stop_mid_arm(key, record, tbl, sources):
        if key[2] == "halving":
            count = 0
            def rec(ev):
                nonlocal count
                record(ev)
                count += 1
                if count == 4:
                    raise InterruptedError("cut mid-arm")
            lt.replay(*key, tbl, sources, receipt()["seconds"], record=rec)
        return lt.replay(*key, tbl, sources, receipt()["seconds"], record=record)

    with pytest.raises(InterruptedError):
        fast_execute(root, evaluate_wrap=stop_mid_arm)

    def altered(key, record, tbl, sources):
        trace = lt.replay(*key, tbl, sources, receipt()["seconds"], record=lambda _: None)
        trace["events"][2]["paid"] += 0.5
        for ev in trace["events"]:
            record(ev)
        return trace

    with pytest.raises(ValueError, match="HOLD"):
        fast_execute(root, evaluate_wrap=altered)
    with pytest.raises(ValueError, match="HOLD"):
        fast_execute(root)

    paired_root = tmp_path / "paired-mismatch"
    def mismatch_anchor(key, record, tbl, sources):
        if key[2] == "halving":
            other = {k: (list(v[0]), list(v[1])) for k, v in tbl.items()}
            ak = lt.order(other, "synthetic", 6900, "candidate")[0]
            other[ak][0][50] += 0.5
            return lt.replay(*key, other, sources, receipt()["seconds"], record=record)
        return lt.replay(*key, tbl, sources, receipt()["seconds"], record=record)

    with pytest.raises(ValueError, match="HOLD"):
        fast_execute(paired_root, evaluate_wrap=mismatch_anchor)
    assert contents(paired_root)[2] is None


@pytest.mark.parametrize("tamper", ["header", "seal", "event", "complete"])
def test_sealed_trace_tampering_triggers_hold_without_overwrite(tmp_path, tamper):
    base = tmp_path / "sealed"
    fast_execute(base)
    root = tmp_path / f"tamper-{tamper}"
    shutil.copytree(base, root)
    with closing(sqlite3.connect(root / "grid.sqlite")) as db:
        if tamper == "header":
            db.execute("UPDATE arms SET header=? WHERE id=0", (b"{}",))
        elif tamper == "seal":
            db.execute("UPDATE arms SET seal=? WHERE id=0", ("0" * 64,))
        elif tamper == "event":
            db.execute("UPDATE events SET data=? WHERE arm=0 AND seq=0", (b"{}",))
        elif tamper == "complete":
            db.execute("UPDATE meta SET value=? WHERE name='complete'", ("0" * 64,))
        db.commit()
    snapshot = contents(root)
    with pytest.raises(ValueError, match="HOLD"):
        fast_execute(root, evaluate_wrap=lambda *_: pytest.fail("Should not re-evaluate sealed grid"))
    assert contents(root) == snapshot
    with pytest.raises(ValueError, match="HOLD"):
        fast_execute(root)


def test_identity_binds_manifest_protocol_archive_tariffs_and_keys(tmp_path, monkeypatch):
    manifest_hash = hashlib.sha256((lt.ROOT / "configs/lcbench_transfer_v1.json").read_bytes()).hexdigest()
    protocol_hash = hashlib.sha256((lt.ROOT / "docs/LCBENCH_069.md").read_bytes()).hexdigest()
    pilot_receipt = dict(
        archive=lt.SPEC["archive_sha256"],
        manifest=manifest_hash,
        protocol=protocol_hash,
        seconds=dict.fromkeys(lt.SPEC["tariff_operations"], 0.001),
    )
    monkeypatch.setattr(grid, "TARIFF_RECEIPT_SHA256", lt.digest(pilot_receipt))
    keys = grid.schedule("development")
    base = grid.identity("development", pilot_receipt, keys)
    for field in ("archive", "manifest", "protocol"):
        bad = dict(pilot_receipt, **{field: "0" * 64})
        with pytest.raises(ValueError, match="Frozen inputs"):
            grid.identity("development", bad, keys)
    bad_tariff = dict(pilot_receipt, seconds=dict(pilot_receipt["seconds"], select=1.0))
    with pytest.raises(ValueError, match="Frozen inputs"):
        grid.identity("development", bad_tariff, keys)
    with patch.dict(lt.SPEC, {"development_seed": 6901}):
        with pytest.raises(ValueError, match="Frozen inputs"):
            grid.identity("development", pilot_receipt, keys)
    assert grid.identity("synthetic", receipt(), [("t", 6900, "random")]) != grid.identity(
        "synthetic", receipt(), [("t", 6901, "random")])
    assert grid.identity("synthetic", receipt(), [("t", 6900, "random")]) != grid.identity(
        "synthetic", receipt(), [("t2", 6900, "random")])
    assert base != grid.identity("synthetic", receipt(), keys)

    root = tmp_path / "key-mismatch"
    fast_execute(root)
    with patch.object(grid, "schedule", return_value=[("synthetic", 6901, p) for p in lt.POLICIES]):
        with pytest.raises(ValueError, match="binding"):
            grid.execute(root, "synthetic", receipt(), lambda *_: pytest.fail(), lambda *_: None)


def test_corrupt_or_missing_journal_rejected_cleanly(tmp_path):
    empty_dir = tmp_path / "empty-init"
    empty_dir.mkdir(mode=0o700)
    (empty_dir / "grid.sqlite").write_bytes(b"")
    with pytest.raises(ValueError, match="private journal"):
        fast_execute(empty_dir)

    missing_dir = tmp_path / "missing-journal"
    with patch.object(lt, "CONFIRMATORY_RELEASED", True):
        with patch.object(grid, "identity", return_value=b"{}"):
            with pytest.raises(ValueError, match="Missing private journal"):
                grid.score_completed(missing_dir, receipt(), lambda _: pytest.fail())


def test_confirmatory_grid_schedule_progress_privacy_and_scoring_gate(tmp_path, monkeypatch):
    from scripts import lcbench_replay
    assert lt.CONFIRMATORY_RELEASED is False
    with pytest.raises(PermissionError):
        lcbench_replay.run("confirmatory", root=tmp_path / "blocked")
    monkeypatch.setattr(lt, "CONFIRMATORY_RELEASED", True)
    keys = grid.schedule("confirmatory")
    assert len(keys) == 1250
    assert set(lt.SPEC["held_out"]).isdisjoint(lt.SPEC["development"])
    assert set(lt.SPEC["held_out"]).isdisjoint(lt.SPEC["excluded"])

    syn_receipt = dict(receipt(), archive=lt.SPEC["archive_sha256"])
    monkeypatch.setattr(grid, "identity", lambda mode, rec, ks: lt.encoded(
        dict(mode=mode, rec=lt.digest(rec), keys=ks)))
    tbl = fast_table(2000, task="syn_held", seed=6901)
    sources = {t: tbl for t in lt.SPEC["development"]}
    progress = []
    def evaluate(key, record):
        return lt.replay(*key, tbl, sources, syn_receipt["seconds"], record=record)
    def stop_early(done, total):
        progress.append((done, total))
        if done == 2:
            raise InterruptedError("partial grid")

    root = tmp_path / "confirmatory-partial"
    with pytest.raises(InterruptedError):
        grid.execute(root, "confirmatory", syn_receipt, evaluate, stop_early)
    assert progress == [(1, 1250), (2, 1250)]
    with pytest.raises(ValueError, match="Entire sealed grid"):
        grid.score_completed(root, syn_receipt, lambda _: pytest.fail("Scored incomplete confirmatory grid"))

    # Full end-to-end synthetic confirmatory seal + scoring gate (without opening real held-out data).
    monkeypatch.setitem(lt.SPEC, "held_out", ["syn_held"])
    monkeypatch.setitem(lt.SPEC, "paired_seeds", [6901])
    monkeypatch.setattr(scoring, "TARIFF_RECEIPT_SHA256", lt.digest(syn_receipt))
    full_root = tmp_path / "confirmatory-full"
    full_progress = []
    grid.execute(full_root, "confirmatory", syn_receipt, evaluate,
                 lambda done, total: full_progress.append((done, total)))
    assert full_progress == [(i, 5) for i in range(1, 6)]
    endpoints_opened = []
    def load_endpoints(task):
        endpoints_opened.append(task)
        return {k: v[1][50] for k, v in tbl.items()}
    hold_copy = tmp_path / "confirmatory-hold"
    shutil.copytree(full_root, hold_copy)
    with closing(sqlite3.connect(hold_copy / "grid.sqlite")) as db:
        db.execute("INSERT INTO meta VALUES ('hold', 'manual hold')")
        db.commit()
    with pytest.raises(ValueError, match="HOLD"):
        grid.score_completed(hold_copy, syn_receipt, lambda _: pytest.fail("Scored grid on HOLD"))

    meta_copy = tmp_path / "confirmatory-extra-meta"
    shutil.copytree(full_root, meta_copy)
    with closing(sqlite3.connect(meta_copy / "grid.sqlite")) as db:
        db.execute("INSERT INTO meta VALUES ('extra', '1')")
        db.commit()
    with pytest.raises(ValueError, match="Unexpected journal metadata"):
        grid.score_completed(meta_copy, syn_receipt, lambda _: pytest.fail("Scored grid with extra metadata"))

    results, summary = grid.score_completed(full_root, syn_receipt, load_endpoints)
    assert endpoints_opened == ["syn_held"] and len(results) == 5 and "contrasts" in summary


def test_relative_path_validation_and_creation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir(mode=0o700)
    os.symlink(real_dir, tmp_path / "sym-parent")
    with pytest.raises(ValueError, match="Private grid directory"):
        fast_execute(Path("sym-parent/child"))
    assert not (real_dir / "child").exists()

    os.symlink(tmp_path / "missing-target", tmp_path / "sym-rel")
    with pytest.raises(ValueError, match="Private grid directory"):
        fast_execute(Path("sym-rel"))

    for bad in (Path(""), Path(".")):
        with pytest.raises(ValueError, match="Private grid directory"):
            fast_execute(bad)

    fast_execute(Path("rel-grid"))
    assert len(contents(tmp_path / "rel-grid")[0]) == 5 and contents(tmp_path / "rel-grid")[2] is not None


def test_non_private_directory_and_symlinked_sidecars_rejected(tmp_path, monkeypatch):
    pub = tmp_path / "public-755"
    pub.mkdir(mode=0o755)
    os.chmod(pub, 0o755)
    with pytest.raises(ValueError, match="Private grid directory"):
        fast_execute(pub)
    assert not (pub / "grid.sqlite").exists()

    monkeypatch.setattr(lt, "CONFIRMATORY_RELEASED", True)
    monkeypatch.setattr(grid, "identity", lambda *_: b"{}")
    with pytest.raises(ValueError, match="Private grid directory"):
        grid.score_completed(pub, receipt(), lambda _: pytest.fail())

    for suffix in ("-journal", "-wal", "-shm"):
        sidecar_dir = tmp_path / f"sidecar{suffix}"
        sidecar_dir.mkdir(mode=0o700)
        (sidecar_dir / "grid.sqlite").write_bytes(b"")
        os.symlink(tmp_path / "target", sidecar_dir / f"grid.sqlite{suffix}")
        with pytest.raises(ValueError, match="sidecar symlink"):
            with grid.journal(sidecar_dir, b"{}", create=False):
                pass


def test_mid_arm_event_sequence_gap_triggers_hold(tmp_path):
    root = tmp_path / "seq-gap"
    def stop_mid_arm(key, record, tbl, sources):
        if key[2] == "halving":
            count = 0
            def rec(ev):
                nonlocal count
                record(ev)
                count += 1
                if count == 4:
                    raise InterruptedError("cut mid-arm")
            lt.replay(*key, tbl, sources, receipt()["seconds"], record=rec)
        return lt.replay(*key, tbl, sources, receipt()["seconds"], record=record)

    with pytest.raises(InterruptedError):
        fast_execute(root, evaluate_wrap=stop_mid_arm)

    with closing(sqlite3.connect(root / "grid.sqlite")) as db:
        db.execute("DELETE FROM events WHERE arm=1 AND seq=1")
        db.commit()

    with pytest.raises(ValueError, match="HOLD"):
        fast_execute(root)
    with pytest.raises(ValueError, match="HOLD"):
        fast_execute(root)



def test_external_checkout_locates_and_validates_published_receipts(tmp_path):
    import shutil
    import pytest
    from prometheus import lcbench_transfer as lt
    from prometheus.lcbench_scoring import TARIFF_RECEIPT_SHA256
    from scripts import lcbench_replay as replay

    checkout = tmp_path / "external_checkout"
    pub = checkout / "evidence" / "lcbench-dev-069"
    pub.mkdir(parents=True)
    for name in ("tariffs.json", "pilot.json"):
        shutil.copy2(lt.ROOT / "evidence" / "lcbench-dev-069" / name, pub / name)
    assert not (checkout / "experiments").exists()

    receipt = replay.load_receipt(checkout)
    pilot = replay.load_pilot(checkout)
    assert lt.digest(receipt) == TARIFF_RECEIPT_SHA256
    assert len(pilot["costs"]) == 25

    with pytest.raises(FileNotFoundError):
        replay.load_receipt(tmp_path / "empty_checkout")

    bad_tariff = tmp_path / "bad_tariff"
    (bad_tariff / "evidence" / "lcbench-dev-069").mkdir(parents=True)
    (bad_tariff / "evidence" / "lcbench-dev-069" / "tariffs.json").write_text("{}")
    with pytest.raises(ValueError, match="Frozen tariff receipt differs"):
        replay.load_receipt(bad_tariff)

    bad_pilot = tmp_path / "bad_pilot"
    (bad_pilot / "evidence" / "lcbench-dev-069").mkdir(parents=True)
    (bad_pilot / "evidence" / "lcbench-dev-069" / "pilot.json").write_text("{}")
    with pytest.raises(ValueError, match="Original pilot differs"):
        replay.load_pilot(bad_pilot)

    sym_checkout = tmp_path / "sym_checkout"
    sym_pub = sym_checkout / "evidence" / "lcbench-dev-069"
    sym_pub.mkdir(parents=True)
    (sym_pub / "tariffs.json").symlink_to(pub / "tariffs.json")
    (sym_pub / "pilot.json").symlink_to(pub / "pilot.json")
    with pytest.raises(ValueError, match="regular file"):
        replay.load_receipt(sym_checkout)
    with pytest.raises(ValueError, match="regular file"):
        replay.load_pilot(sym_checkout)


def test_score_confirmatory_requires_release_and_durable_seal(tmp_path, monkeypatch):
    from array import array
    import copy
    import shutil
    import pytest
    from prometheus import lcbench_grid as grid, lcbench_scoring as ls, lcbench_transfer as lt
    from scripts import lcbench_replay as replay

    assert lt.CONFIRMATORY_RELEASED is False
    with pytest.raises(PermissionError, match="Held-out access disabled"):
        replay.score_confirmatory(root=tmp_path / "unused_journal")

    checkout = tmp_path / "checkout"
    pub = checkout / "evidence" / "lcbench-dev-069"
    pub.mkdir(parents=True)
    shutil.copy2(lt.ROOT / "evidence" / "lcbench-dev-069" / "tariffs.json", pub / "tariffs.json")

    def synth_table(offset):
        times = array("d", [0.001 * ep for ep in range(52)])
        return {
            f"cfg_{i:04d}": (
                times,
                array("d", [min(0.95, 0.1 + 0.01 * ep + ((i + offset) % 50) * 0.004) for ep in range(52)]),
            )
            for i in range(2000)
        }

    synth_data = {
        "dev_a": synth_table(1),
        "dev_b": synth_table(7),
        "held_x": synth_table(13),
        "held_y": synth_table(29),
    }
    synth_spec = copy.deepcopy(lt.SPEC)
    synth_spec["development"] = ["dev_a", "dev_b"]
    synth_spec["held_out"] = ["held_x", "held_y"]
    synth_spec["paired_seeds"] = [6901]

    endpoint_calls = []

    def fake_tables(path, *, target=None):
        requested = set(synth_spec["development"])
        if target is not None:
            endpoint_calls.append(target)
            requested.add(target)
        return {name: synth_data[name] for name in requested}

    monkeypatch.setattr(lt, "CONFIRMATORY_RELEASED", True)
    monkeypatch.setattr(lt, "SPEC", synth_spec)
    monkeypatch.setattr(ls, "SPEC", synth_spec)
    monkeypatch.setattr(lt, "development_tables", fake_tables)
    monkeypatch.setattr(
        grid,
        "identity",
        lambda mode, receipt, keys: lt.encoded(dict(version=1, mode=mode, keys=keys)),
    )

    journal_dir = tmp_path / "synth_journal"
    receipt = replay.load_receipt(checkout)
    keys = grid.schedule("confirmatory")
    assert len(keys) == 2 * len(lt.POLICIES)

    sources = {name: synth_data[name] for name in synth_spec["development"]}
    prior_hash = lt.digest(lt.prior(list(sources.values())))
    completed_arms = 0

    def partial_eval(key, record):
        nonlocal completed_arms
        if completed_arms >= 5:
            raise RuntimeError("Simulated mid-grid interruption")
        task, seed, policy = key
        trace = lt.replay(task, seed, policy, synth_data[task], sources, receipt["seconds"], record=record)
        completed_arms += 1
        return dict(trace, prior=prior_hash)

    with pytest.raises(RuntimeError, match="Simulated mid-grid interruption"):
        grid.execute(journal_dir, "confirmatory", receipt, partial_eval, lambda c, t: None)

    with pytest.raises(ValueError, match="Entire sealed grid required"):
        replay.score_confirmatory(root=journal_dir, archive=tmp_path / "dummy.zip", checkout=checkout)
    assert endpoint_calls == []

    def full_eval(key, record):
        task, seed, policy = key
        trace = lt.replay(task, seed, policy, synth_data[task], sources, receipt["seconds"], record=record)
        return dict(trace, prior=prior_hash)

    grid.execute(journal_dir, "confirmatory", receipt, full_eval, lambda c, t: None)
    assert endpoint_calls == []

    results, summary = replay.score_confirmatory(
        root=journal_dir, archive=tmp_path / "dummy.zip", checkout=checkout
    )
    assert endpoint_calls == ["held_x", "held_y"]
    assert set(results) == set(keys)
    assert isinstance(summary["go"], bool)
