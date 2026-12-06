import pytest

from scripts.qualify_r2 import STRATEGIES, specification, verify
from prometheus.search import Plan, select_strategy
from prometheus.search_space import Space


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_qualification_contract(strategy):
    spec = specification(strategy)
    plan = Plan(**spec["plan"])
    candidates = Space(**spec["space"]).candidates()
    select_strategy(strategy, plan)(candidates, plan.search_seed)
    assert len(candidates) > plan.candidate_limit == 2
    assert (plan.epochs, plan.validation_epochs) == (1, 4)
    assert spec["trainer"]["dataset"] == "a_quarter" and not spec["trainer"]["download"]
    assert plan.storage_limit_bytes == 2 << 30


def test_qualification_rejects_missing_checkpoint_and_changed_charge():
    spec = specification(STRATEGIES[0])
    rows = [dict(phase=p, candidate=c, outcome=dict(state="COMPLETE", evidence=dict(checkpoint=c)))
            for p, c in (("search", "a"), ("search", "b"), ("validation", "a"))]
    result = dict(status="CANDIDATE_LIMIT", validation_mean=1, evaluations=rows, elapsed_ns=3,
                  phase_elapsed_ns=dict(search=2, validation=1),
                  phase_remaining_ns=dict(search=420*10**9-2, validation=240*10**9-1))
    verify(result, spec["plan"])
    with pytest.raises(RuntimeError):
        verify(dict(result, elapsed_ns=4), spec["plan"])
    rows[-1]["outcome"]["evidence"]["checkpoint"] = None
    with pytest.raises(RuntimeError):
        verify(result, spec["plan"])
