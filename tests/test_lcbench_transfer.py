import io
import json
import math

import pytest

from prometheus import lcbench_transfer as lt
from prometheus.lcbench_scoring import analyze, score, _score_grid as score_grid, verify_ledger


def table():
    return {str(i): (list(range(52)), [float(i)]*52) for i in range(67)}


def test_stream_skips_opaque_values_across_boundaries():
    nested = {"quoted": "a"*65510+'"{[]}', "v": [1,2]}
    s = lt.Stream(io.BytesIO(lt.encoded({"x":{"0":nested},"y":{"1":nested}})))
    items = [(t,k,json.loads(s.record())) for t in s.keys() for k in s.keys()]
    assert items == [("x","0",nested),("y","1",nested)]


def test_ranks_gate_placebo_and_vacancies():
    keys = [str(i) for i in range(16)]
    h = {k:float(i) for i,k in enumerate(keys)}
    assert lt.agreement(h,h)[1] and lt.agreement(dict.fromkeys(keys,0),h) == (None,False)
    assert lt.agreement(dict(h, **{"0":None}),h) == (None,False)
    assert lt.ranks({"a":2,"b":2,"c":3}) == {"a":.25,"b":.25,"c":1}
    assert lt.promote({"c":None,"b":3,"a":3},None,1) == ["a"]
    assert lt.promote({"c":None,"a":3},None,2) == ["a"]
    placebo = lt.shuffle_prior(h,"adult",6900)
    assert placebo != h and sorted(placebo.values()) == sorted(h.values())


def test_oracle_charges_and_censors_without_revealing():
    t = table()
    t["1"][1][9] = math.nan
    oracle = lt.Oracle(t,{},["0","1","2"])
    assert oracle.budget == 1200
    assert oracle.buy("1",3) == 1 and oracle.buy("1",9) is None
    assert [e["paid"] for e in oracle.events] == [3,6]
    with pytest.raises(ValueError):
        oracle.buy("1",9)
    oracle.charge(1190,["decision","fixture"])
    with pytest.raises(lt.Exhausted):
        oracle.buy("1",50)
    assert oracle.events[-1] == dict(event=["buy","1",9,50],paid=1,censored=True)
    t["2"][0][20] = -1
    oracle = lt.Oracle(t,{},["0","1","2"])
    assert oracle.buy("2",3) == 2
    with pytest.raises(ValueError,match="runtime"):
        oracle.buy("2",27)


@pytest.mark.parametrize("policy",lt.POLICIES)
def test_paired_replay_seals_and_anchor_charges(policy):
    t = table()
    prices = dict.fromkeys(("order","prior","placebo","gate","rank","blend","select"),.001)
    sources = {task:t for task in lt.SPEC["development"] if task != "adult"}
    args = ("adult",6900,policy,t,sources,prices)
    trace = lt.replay(*args)
    assert trace == lt.replay(*args)
    buys = [e for e in trace["events"] if e["event"][0]=="buy"]
    assert [e["event"][1] for e in buys[:3]] == lt.order(t,"adult",6900,"candidate")[:3]
    assert all(e["paid"] == 50 for e in buys[:3])
    stats = score(trace,lt.digest(trace),range(67))
    assert 0 <= stats["regret"] <= stats["integral"] <= 1
    with pytest.raises(ValueError,match="digest"):
        score(trace,"wrong",range(67))
    with pytest.raises(ValueError,match="Development"):
        lt.replay("helena",*args[1:])
    with pytest.raises(ValueError,match="history"):
        lt.replay("adult",6900,policy,t,dict(sources,adult=t),prices)


def test_task_paired_bootstrap_and_harm_rule():
    scores = {(t,s,p): (.25 if p=="gated" else .375)
              for t in lt.SPEC["held_out"] for s in lt.SPEC["paired_seeds"] for p in lt.POLICIES}
    result = analyze(scores)
    assert result["go"] and result["gating_supported"] and result["harmed"] == 0
    assert result["contrasts"]["halving"]["ci"] == [.125,.125]
    del scores[next(iter(scores))]
    with pytest.raises(ValueError,match="Incomplete"):
        analyze(scores)


def test_censored_purchase_never_reads_accuracy():
    class Sealed:
        def __getitem__(self, epoch):
            pytest.fail("Read an unpaid observation")

    t = table()
    times, _ = t["4"]
    t["4"] = times, Sealed()
    oracle = lt.Oracle(t, {}, ["0", "1", "2"])
    oracle.charge(oracle.budget - 2, ["decision", "fixture"])
    with pytest.raises(lt.Exhausted):
        oracle.buy("4", 3)
    assert "score" not in oracle.events[-1] and "4" not in oracle.last


def test_unaffordable_order_retains_censored_anchor_prefix():
    t = table()
    sources = {task: t for task in lt.SPEC["development"] if task != "adult"}
    with pytest.raises(ValueError, match="escrow") as caught:
        lt.replay("adult", 6900, "random", t, sources, {"order": 1201})
    assert caught.value.partial_events == [
        {"event": ["decision", "order"], "paid": 1200, "censored": True}
    ]


def test_incomplete_seals_block_normalization_access():
    def forbidden(*args):
        pytest.fail("Access before the grid is sealed")
    with pytest.raises(ValueError, match="Incomplete"):
        score_grid(forbidden, {}, forbidden)


def test_equal_blends_and_source_means_preserve_mathematical_ties():
    keys = "zabcdygh"
    p = dict(zip(keys, range(8)))
    q = dict(zip(keys, (5, 4, 3, 2, 1, 0, 6, 7)))
    assert lt.promote(p, q, 4) == list("abgh")
    sources = [{k: (None, [v]*51) for k, v in scores.items()} for scores in (p, q)]
    h = lt.prior(sources)
    assert len({h[k] for k in "zabcdy"}) == 1


def test_exact_spearman_gate_boundary():
    values = dict(enumerate(range(16)))
    history = values.copy()
    history[0], history[13] = history[13], history[0]
    history[1], history[2] = history[2], history[1]
    assert lt.agreement(values, history) == (.5, True)
    history[3], history[4] = history[4], history[3]
    assert not lt.agreement(values, history)[1]


def test_anytime_cannot_borrow_future_score_or_swap_cost_subtotals():
    events = [dict(event=["decision", "order"], paid=5.0000000001, censored=False)]
    for k in "abc":
        events.extend([dict(event=["decision", "select"], paid=0., censored=False),
                       dict(event=["buy", k, 0, 50], paid=1., score=1., censored=False)])
    trace = dict(events=events, training=3., decisions=events[0]["paid"], budget=24.)
    assert score(trace, lt.digest(trace), [0.,1.])["anytime"] == [1.,0.,0.,0.]
    trace["decisions"], trace["training"] = trace["training"], trace["decisions"]
    with pytest.raises(ValueError, match="subtotal"):
        verify_ledger(trace)


def test_full_hash_grid_with_empty_ledgers_cannot_open_endpoints():
    from prometheus import lcbench_scoring as scoring
    # A synthetic receipt allows the test to run without the private pilot archive.
    receipt = {"seconds": dict.fromkeys(lt.SPEC["tariff_operations"], 0.001)}
    def load(key):
        return dict(zip(("task", "seed", "policy"), key), budget=24., events=[],
                    training=0., decisions=0.)
    seals = {(t,s,p): lt.digest(load((t,s,p))) for t in lt.SPEC["held_out"]
             for s in lt.SPEC["paired_seeds"] for p in lt.POLICIES}
    def forbidden(task):
        pytest.fail("Normalization opened on a ledger without paid anchors")
    with pytest.raises(ValueError, match="tariff receipt"):
        score_grid(load, seals, forbidden, tariff_receipt=receipt)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scoring, "TARIFF_RECEIPT_SHA256", lt.digest(receipt))
        with pytest.raises(ValueError, match="anchor"):
            score_grid(load, seals, forbidden, tariff_receipt=receipt)


def test_empty_survivors_skip_later_promotions():
    rows = table()
    for _, scores in rows.values():
        scores[3] = math.nan
    prices = dict.fromkeys(lt.SPEC["tariff_operations"], .001)
    sources = {task: rows for task in lt.SPEC["development"] if task != "adult"}
    trace = lt.replay("adult", 6900, "halving", rows, sources, prices)
    ranks = [e for e in trace["events"] if e["event"] == ["decision", "rank"]]
    assert len(ranks) == 4   # 64 unique starts form four cohorts


def test_normalization_checks_configuration_identity(monkeypatch):
    from prometheus import lcbench_scoring as scoring
    receipt = {"seconds": dict.fromkeys(lt.SPEC["tariff_operations"], 0.)}
    monkeypatch.setattr(scoring, "TARIFF_RECEIPT_SHA256", lt.digest(receipt))
    def load(key):
        events = [dict(event=["decision", "order"], paid=0., censored=False)]
        for k in "0123":
            events.append(dict(event=["decision", "select"], paid=0., censored=False))
            buy = dict(event=["buy", k, 0, 50], paid=21. if k=="3" else 1., censored=k=="3")
            if k != "3":
                buy["score"] = 1.
            events.append(buy)
        return dict(zip(("task", "seed", "policy"), key), budget=24., training=24.,
                    decisions=0., events=events)
    seals = {(t,s,p): lt.digest(load((t,s,p))) for t in lt.SPEC["held_out"]
             for s in lt.SPEC["paired_seeds"] for p in lt.POLICIES}
    with pytest.raises(ValueError, match="differs from benchmark"):
        score_grid(load, seals, lambda _: {str(i): float(i) for i in range(2000)},
                   tariff_receipt=receipt)


@pytest.mark.parametrize("harmed", [5, 6])
def test_task_harm_limit_and_gate_attribution_are_separate(harmed):
    scores = {}
    for i, task in enumerate(lt.SPEC["held_out"]):
        for j, seed in enumerate(lt.SPEC["paired_seeds"]):
            base = .375 if j % 2 else .5
            for p in lt.POLICIES:
                scores[task, seed, p] = base
            scores[task, seed, "halving"] += -.125 if i < harmed else .125
    result = analyze(scores)
    assert result["harmed"] == harmed and result["go"] == (harmed == 5)
    assert not result["gating_supported"]


def test_verify_ledger_rejects_boolean_numeric_fields():
    def valid_trace():
        return {
            "task": "t", "seed": 6900, "policy": "random",
            "budget": 1.0, "training": 0.125, "decisions": 0.875,
            "events": [
                {"event": ["decision", "order"], "paid": 0.0, "censored": False},
                {"event": ["decision", "select"], "paid": 0.0, "censored": False},
                {"event": ["buy", "a", 0, 50], "paid": 0.05, "censored": False, "score": 1.0},
                {"event": ["decision", "select"], "paid": 0.0, "censored": False},
                {"event": ["buy", "b", 0, 50], "paid": 0.05, "censored": False, "score": 1.0},
                {"event": ["decision", "select"], "paid": 0.0, "censored": False},
                {"event": ["buy", "c", 0, 50], "paid": 0.025, "censored": False, "score": 1.0},
                {"event": ["decision", "select"], "paid": 0.875, "censored": True},
            ],
        }

    t_budget = valid_trace()
    t_budget["budget"] = True
    with pytest.raises(ValueError, match="budget"):
        verify_ledger(t_budget)

    t_paid = valid_trace()
    t_paid["budget"] = 16.0
    t_paid["training"] = 2.0
    t_paid["decisions"] = 14.0
    t_paid["events"][2]["paid"] = True
    t_paid["events"][7]["paid"] = 14.0
    with pytest.raises(ValueError, match="charge"):
        verify_ledger(t_paid)

    t_sub = valid_trace()
    t_sub["events"][7]["paid"] = 0.0
    t_sub["events"][7]["censored"] = False
    t_sub_false = {**t_sub, "decisions": False}
    with pytest.raises(ValueError, match="subtotal"):
        verify_ledger(t_sub_false)

    t_score = valid_trace()
    t_score["events"][2]["score"] = True
    with pytest.raises(ValueError, match="Malformed observed score"):
        verify_ledger(t_score)
