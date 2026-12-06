"""Seeded aging evolution over the same finite panel as random search and TPE."""
from functools import partial
import math
import platform
import random
from statistics import mean

from .memory.search_history import SearchHold


def evolution_factory(plan, *, population_size=8, tournament_size=3, max_draws=16):
    return partial(EvolutionSearch, direction=plan.direction, population_size=population_size,
                   tournament_size=tournament_size, max_draws=max_draws)


def neighbors(left, right):
    if left["family"] != right["family"]:
        return True
    a, b = left["parameters"], right["parameters"]
    if left["family"] != "small_cnn":
        return False
    x, y = a["channels"], b["channels"]
    if x == y:
        return a["hidden_features"] != b["hidden_features"]
    if a["hidden_features"] != b["hidden_features"]:
        return False
    if len(x) == len(y):
        return sum(i != j for i, j in zip(x, y)) == 1
    short, long = sorted((x, y), key=len)
    return len(long) == len(short) + 1 and any(
        long[:i] + long[i+1:] == short for i in range(len(long)))


class EvolutionSearch:
    requires_verified_scores = True

    def __init__(self, candidates, seed, *, direction, population_size=8,
                 tournament_size=3, max_draws=16):
        if (direction not in ("min", "max")
                or type(population_size) is not int or population_size < 1
                or type(tournament_size) is not int or tournament_size < 1
                or type(max_draws) is not int or not 1 <= max_draws <= 128):
            raise ValueError("Invalid evolutionary strategy configuration")
        self.candidates = dict(sorted(candidates.items()))
        self.seed, self.direction = seed, direction
        self.population_size, self.tournament_size = population_size, tournament_size
        self.max_draws = max_draws
        self.rng = random.Random(seed)
        self.population = []
        self.used = set()
        self.pending = None
        self.proposal_trace = None

    def specification(self):
        return dict(id="aging-evolution", version=1, seed=self.seed, direction=self.direction,
                    python=platform.python_version(), population_size=self.population_size,
                    tournament_size=self.tournament_size, max_draws=self.max_draws,
                    mutation="family-or-single-stage-edit-or-hidden", fallback="uniform-remaining",
                    failed="consume-without-population-entry")

    def ask_for(self, token):
        if self.pending is not None:
            raise SearchHold("HOLD: unresolved evolutionary proposal")
        remaining = sorted(self.candidates.keys() - self.used)
        self.proposal_trace = []
        if not remaining:
            return None
        if len(self.population) < self.population_size:
            key = self.rng.choice(remaining)
            self.proposal_trace.append(dict(method="initialization", candidate=key))
        else:
            tournament = self.rng.sample(self.population, min(self.tournament_size, len(self.population)))
            sign = 1 if self.direction == "min" else -1
            parent, _ = min(tournament, key=lambda item: (sign * item[1], item[0]))
            choices = [key for key, model in self.candidates.items()
                       if key != parent and neighbors(self.candidates[parent], model)]
            key = None
            for _ in range(self.max_draws):
                if not choices:
                    break
                child = self.rng.choice(choices)
                accepted = child not in self.used
                self.proposal_trace.append(dict(method="mutation", parent=parent,
                    tournament=[item[0] for item in tournament], candidate=child,
                    disposition="accepted" if accepted else "duplicate"))
                if accepted:
                    key = child
                    break
            if key is None:
                key = self.rng.choice(remaining)
                self.proposal_trace.append(dict(method="fallback", candidate=key))
        self.pending = token, key
        return key

    def replay_ask(self, token, key, trace):
        if self.ask_for(token) != key or self.proposal_trace != trace:
            raise SearchHold("HOLD: evolutionary replay differs from recorded proposal")

    def tell_for(self, token, candidate, outcomes):
        if self.pending != (token, candidate) or not outcomes:
            raise SearchHold("HOLD: evolutionary proposal association mismatch")
        states = {row["state"] for row in outcomes}
        if not states <= {"COMPLETE", "FAILED"}:
            raise SearchHold("HOLD: unresolved evolutionary outcome")
        if states == {"COMPLETE"}:
            scores = [row["score"] for row in outcomes]
            if any(type(score) not in (int, float) or not math.isfinite(score) for score in scores):
                raise SearchHold("HOLD: invalid evolutionary score")
            self.population.append((candidate, mean(scores)))
            if len(self.population) > self.population_size:
                self.population.pop(0)
        self.used.add(candidate)
        self.pending = None

    def restore_for(self, token, candidate, outcomes):
        self.tell_for(token, candidate, outcomes)
