from dataclasses import replace
import json
import sqlite3

import pytest

from prometheus import search
from prometheus.memory.search_history import SearchHistory, SearchHold
from prometheus.search_evolution import EvolutionSearch, neighbors
from test_r2_search import PLAN, SPACE, Synthetic, inline


def outcome(score):
    return [{"state": "COMPLETE", "score": score, "evidence": {}}]


@pytest.mark.parametrize("direction", ["min", "max"])
def test_exhaustion_aging_and_replay(direction):
    panel = SPACE.candidates()
    first, replay = [EvolutionSearch(panel, 17, direction=direction,
                                    population_size=2, max_draws=2) for _ in range(2)]
    visited = []
    for i in range(len(panel)):
        token = str(i)
        key = first.ask_for(token)
        assert key in panel and key not in visited
        visited.append(key)
        trace = first.proposal_trace
        for draw in trace:
            if draw["method"] == "mutation":
                assert neighbors(panel[draw["parent"]], panel[draw["candidate"]])
                scores = dict(first.population)
                sign = 1 if direction == "min" else -1
                assert draw["parent"] == min(draw["tournament"], key=lambda k: (sign*scores[k], k))
        assert len(trace) <= 3
        replay.replay_ask(token, key, trace)
        first.tell_for(token, key, outcome(i))
        replay.restore_for(token, key, outcome(i))
        assert first.population == replay.population == [(k, j) for j, k in enumerate(visited)
                                                        if j >= i-1]
    assert first.ask_for("end") is None


def test_failed_and_unresolved_outcomes():
    s = EvolutionSearch(SPACE.candidates(), 1, direction="max")
    assert s.population_size == 8
    key = s.ask_for("a")
    with pytest.raises(SearchHold):
        s.ask_for("b")
    with pytest.raises(SearchHold):
        s.tell_for("a", key, [{"state": "HOLD"}])
    s.tell_for("a", key, [{"state": "FAILED"}])
    assert key in s.used and not s.population
    with pytest.raises(SearchHold):
        s.tell_for("a", key, outcome(1))
    with pytest.raises(SearchHold, match="replay"):
        s.replay_ask("b", "invalid", [])


def test_interruption_replays_durable_population(tmp_path, monkeypatch):
    def callbacks(strategy, method, args, deadline):
        with search.controller_deadline(deadline):
            return strategy, getattr(strategy, method)(*args)

    monkeypatch.setattr(search, "strategy_call", callbacks)
    monkeypatch.setattr(search, "supervise", inline)
    plan = replace(PLAN, candidate_limit=4)
    factory = search.select_strategy({"name": "evolution", "population_size": 2}, plan)
    original = SearchHistory.issue

    def interrupt(self, *args):
        if len(self.generations()) == 3:
            raise KeyboardInterrupt
        return original(self, *args)

    root = tmp_path / "interrupted"
    with monkeypatch.context() as m:
        m.setattr(SearchHistory, "issue", interrupt)
        with pytest.raises(KeyboardInterrupt):
            search.run_search(root, SPACE, plan, Synthetic(), strategy_factory=factory)
    def records(path):
        with sqlite3.connect(path / "search.sqlite3") as db:
            return [(key, json.loads(trace)) for key, trace in db.execute(
                "SELECT candidate,sampler_trace FROM generation_intents ORDER BY position")]
    saved = records(root)
    resumed = search.run_search(root, SPACE, plan, Synthetic(), strategy_factory=factory, resume=True)
    fresh_root = tmp_path / "fresh"
    fresh = search.run_search(fresh_root, SPACE, plan, Synthetic(), strategy_factory=factory)
    assert saved == records(root)[:3]
    assert records(root) == records(fresh_root)
    assert resumed["incumbent"] == fresh["incumbent"]
    assert resumed["validation_mean"] == fresh["validation_mean"]
