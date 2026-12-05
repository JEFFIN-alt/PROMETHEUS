"""Sequential Optuna TPE over the canonical finite panel. No Optuna database."""
from functools import partial
from importlib.metadata import version
import json
import platform
import random
from statistics import mean

from .memory.search_history import SearchHold


OPTUNA_VERSION = "5.1.0"


def tpe_factory(plan, *, startup_trials, max_draws=16):
    return partial(TPESearch, direction=plan.direction, startup_trials=startup_trials,
                   max_draws=max_draws)


class TPESearch:
    requires_verified_scores = True

    def __init__(self, candidates, seed, *, direction, startup_trials, max_draws):
        import optuna
        if version("optuna") != OPTUNA_VERSION or optuna.__version__ != OPTUNA_VERSION:
            raise ValueError(f"TPE requires optuna=={OPTUNA_VERSION}")
        if (direction not in ("min", "max") or type(startup_trials) is not int or startup_trials < 0
                or type(max_draws) is not int or not 1 <= max_draws <= 128):
            raise ValueError("Invalid TPE direction, startup count or draw limit")
        self.seed, self.direction = seed, direction
        self.startup_trials, self.max_draws = startup_trials, max_draws
        self.params = {}
        self.by_tuple = {}
        for key, model in sorted(candidates.items()):
            family, options = model["family"], model["parameters"]
            params = {"family": family}
            if family == "small_cnn":
                params.update(channels=json.dumps(list(options["channels"]), separators=(",", ":")),
                              hidden_features=options["hidden_features"])
            elif family != "linear" or options:
                raise ValueError("Unsupported TPE architecture")
            self.params[key] = params
            self.by_tuple[self.coordinates(params)] = key
        if len(self.by_tuple) != len(self.params):
            raise ValueError("Ambiguous TPE parameterization")
        self.choices = {name: sorted({p[name] for p in self.params.values() if name in p})
                        for name in ("family", "channels", "hidden_features")}
        self.study = optuna.create_study(study_name="prometheus-tpe", storage=None,
            direction={"min": "minimize", "max": "maximize"}[direction],
            sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup_trials,
                                               multivariate=False, constant_liar=False),
            pruner=optuna.pruners.NopPruner())
        self.fallback_rng = random.Random(seed)
        self.used = set()
        self.pending = None
        self.proposal_trace = None

    @staticmethod
    def coordinates(params):
        return params["family"], params.get("channels"), params.get("hidden_features")

    def specification(self):
        return dict(id="optuna-tpe", version=1, optuna=OPTUNA_VERSION, seed=self.seed,
                    numpy=version("numpy"), python=platform.python_version(),
                    direction=self.direction, startup_trials=self.startup_trials,
                    max_draws=self.max_draws, multivariate=False, constant_liar=False,
                    pruning=False, fallback="seeded-uniform-remaining", storage="in-memory")

    def ask_for(self, token):
        from optuna.trial import TrialState
        if self.pending is not None:
            raise SearchHold("HOLD: TPE has an unresolved proposal")
        remaining = sorted(self.params.keys() - self.used)
        self.proposal_trace = []
        if not remaining:
            return None
        complete = len(self.study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
        for index in range(self.max_draws + 1):
            fallback = index == self.max_draws
            if fallback:
                chosen = self.fallback_rng.choice(remaining)
                self.study.enqueue_trial(self.params[chosen])
            trial = self.study.ask()
            trial.set_user_attr("proposal_token", token)
            family = trial.suggest_categorical("family", self.choices["family"])
            if family == "small_cnn":
                for name in ("channels", "hidden_features"):
                    trial.suggest_categorical(name, self.choices[name])
            key = self.by_tuple.get(self.coordinates(trial.params))
            disposition = "accepted"
            if key is None:
                disposition = "invalid"
            elif key in self.used:
                disposition = "duplicate"
            if fallback and key != chosen:
                raise SearchHold("HOLD: Optuna did not return the queued fallback")
            self.proposal_trace.append(dict(number=trial.number, params=trial.params, candidate=key,
                disposition=disposition, method="fallback" if fallback else "sampler",
                completed_before_ask=complete))
            if disposition == "accepted":
                self.pending = token, key, trial.number
                return key
            self.study.tell(trial, state=TrialState.FAIL)
        raise SearchHold("HOLD: queued TPE fallback failed panel validation")

    def replay_ask(self, token, key, trace):
        # Rebuild only in private memory. The ledger has already chosen the candidate.
        if not isinstance(trace, list) or not trace or len(trace) > self.max_draws + 1:
            raise SearchHold("HOLD: missing or invalid Optuna trial association")
        if self.ask_for(token) != key or self.proposal_trace != trace:
            raise SearchHold("HOLD: Optuna replay differs from the recorded proposal")

    def tell_for(self, token, candidate, outcomes):
        from optuna.trial import TrialState
        if self.pending is None or self.pending[:2] != (token, candidate) or not outcomes:
            raise SearchHold("HOLD: Optuna trial association mismatch")
        number = self.pending[2]
        states = {r["state"] for r in outcomes}
        if states == {"COMPLETE"}:
            self.study.tell(number, mean(r["score"] for r in outcomes))
        elif states <= {"COMPLETE", "FAILED"}:
            self.study.tell(number, state=TrialState.FAIL)
        else:
            raise SearchHold("HOLD: unresolved evaluation cannot be supplied to TPE")
        self.used.add(candidate)
        self.pending = None

    def restore_for(self, token, candidate, outcomes):
        self.tell_for(token, candidate, outcomes)
