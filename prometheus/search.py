"""Sequential R2-A controller. All wall-time limits are explicit seconds."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
import multiprocessing
import os
import signal
from statistics import mean
from typing import Protocol

from .gpu_scope import clock

# Include CLI startup and scientific-library imports in a newly opened budget.
_cli_start = clock() if __name__ == "__main__" else None

from .memory.canonical import Record
from .memory.search_history import SearchHistory, SearchHold
from .search_space import SeededRandom, positive


@dataclass(frozen=True)
class Plan:
    search_seed: int
    seeds: tuple
    validation_seeds: tuple
    epochs: int
    total_seconds: int
    trial_seconds: int
    reserve_seconds: int
    candidate_limit: int
    direction: str = "min"

    def __post_init__(self):
        seeds = (*self.seeds, *self.validation_seeds)
        if (not self.seeds or not self.validation_seeds or len(set(seeds)) != len(seeds)
                or any(type(s) is not int or not 0 <= s < 2**32 for s in (*seeds, self.search_seed))
                or not all(map(positive, (self.epochs, self.total_seconds, self.trial_seconds,
                                          self.reserve_seconds, self.candidate_limit)))
                or self.reserve_seconds < len(self.validation_seeds) * self.trial_seconds
                or self.reserve_seconds >= self.total_seconds or self.direction not in ("min", "max")):
            raise ValueError("Invalid seed, fidelity, direction or shared time budget")


class EvaluationFailure(Exception):
    """Objective-declared terminal failure with known disposition and cost."""


class Objective(Protocol):
    def contract(self, space, plan) -> dict: ...
    def evaluate(self, request) -> tuple: ...
    def verify(self, request, outcome) -> None: ...


@contextmanager
def controller_deadline(end):
    """Bound controller-side data hashing and replay on the local main thread."""
    remaining = (end - clock()) / 1e9
    if remaining <= 0:
        raise TimeoutError("Cumulative search deadline elapsed")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise SearchHold("HOLD: process already owns a real-time timer")

    def expire(signum, frame):
        raise TimeoutError("Cumulative search deadline elapsed")

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
        if clock() > end:
            raise TimeoutError("Cumulative search deadline elapsed")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _worker(pipe, objective, request, deadline):
    try:
        remaining = (deadline - clock()) / 1e9
        if remaining <= 0:
            return
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        try:
            score, evidence = objective.evaluate(request)
            if type(score) not in (float, int) or not math.isfinite(score):
                raise ValueError("Invalid objective score")
            outcome = dict(state="COMPLETE", score=score, evidence=evidence)
        except EvaluationFailure as error:
            outcome = dict(state="FAILED", detail=str(error)[:500])
        except Exception as error:
            outcome = dict(state="HOLD", detail=f"{type(error).__name__}: {error}"[:500])
        pipe.send(outcome)
    finally:
        pipe.close()


def supervise(objective, request, deadline):
    return _supervise(_worker, (objective, request), deadline)


def _owned_worker(pipe, parent, target, args, deadline):
    import ctypes
    # Arm the Linux parent-death signal before either training or sampler side effects.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        return
    target(pipe, *args, deadline)


def _supervise(target, args, deadline):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_owned_worker, args=(writer, os.getpid(), target, args, deadline))
    try:
        proc.start()
        writer.close()
        if not reader.poll(max(0, (deadline - clock()) / 1e9)):
            raise SearchHold("HOLD: worker time budget expired")
        try:
            result = reader.recv()
        except EOFError as error:
            raise SearchHold("HOLD: worker exited without a terminal outcome") from error
        proc.join(max(0, (deadline - clock()) / 1e9))
        if proc.exitcode != 0 or clock() > deadline:
            raise SearchHold("HOLD: worker closeout exceeded its grant")
        return result
    finally:
        reader.close()
        writer.close()
        if proc.pid is not None:
            if proc.is_alive():
                proc.kill()
                proc.join(1.0)
            if proc.exitcode is None:
                raise SearchHold("HOLD: CPU worker termination remains unresolved")
            proc.close()


def _strategy_worker(pipe, strategy, method, args, deadline):
    remaining = (deadline - clock()) / 1e9
    if remaining <= 0:
        return
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        value = getattr(strategy, method)(*args)
        pipe.send((strategy, value))
    finally:
        pipe.close()


def local_random(strategy):
    return type(strategy) is SeededRandom


def strategy_call(strategy, method, args, deadline):
    # The built-in random adapter has bounded, in-memory Python operations. Token-aware
    # external implementations run in a supervised process with their own deadline.
    with controller_deadline(deadline):
        if local_random(strategy):
            return strategy, getattr(strategy, method)(*args)
        return _supervise(_strategy_worker, (strategy, method, args), deadline)


def run_search(root, space, plan, objective: Objective, *, resume=False, strategy_factory=SeededRandom):
    """Create a fresh search directory, or explicitly reopen its original budget."""
    with SearchHistory.open(root, resume=resume, started=_cli_start, defer_receipts=True) as ledger:
        campaign = ledger.campaign()
        seconds = plan.total_seconds
        if resume:
            frozen = json.loads(campaign["spec"])
            seconds = frozen["plan"]["total_seconds"]
            if plan.total_seconds != seconds:
                raise SearchHold("HOLD: frozen search budget differs")
        end = campaign["start"] + seconds * 10**9
        search_end = end - plan.reserve_seconds * 10**9
        grant = plan.trial_seconds * 10**9
        terminal = resume and campaign["ended"] is not None
        # An explicit terminal readback has a fresh inspection timeout and no dispatch authority.
        setup_end = clock() + seconds * 10**9 if terminal else search_end
        try:
            with controller_deadline(setup_end):
                ledger.check_database()
                if resume:
                    ledger.bind(frozen)
                    ledger.check_receipts()
                candidates = space.candidates()
                strategy = strategy_factory(candidates, plan.search_seed)
                if getattr(strategy, "direction", plan.direction) != plan.direction:
                    raise ValueError("Strategy and objective direction differ")
                if terminal and hasattr(objective, "readback_contract"):
                    context = objective.readback_contract(space, plan, frozen["objective"])
                else:
                    context = objective.contract(space, plan)
                spec = dict(version=1, strategy=strategy.specification(),
                            candidates=candidates, space=dict(version=space.version, shape=space.shape,
                                classes=space.classes, max_parameters=space.max_parameters), objective=context,
                            plan=asdict(plan), pruning=False)
                if "generations" in campaign.keys():
                    spec.update(version=2, strategy_adapter=[type(strategy).__module__, type(strategy).__qualname__])
                ledger.bind(spec)
        except TimeoutError:
            if not terminal:
                ledger.stop("HOLD")
            raise
        past = {}

        def request_for(key, seed):
            identity = Record.make("search-evaluation", dict(candidate=key, seed=seed,
                epochs=plan.epochs, trial_seconds=plan.trial_seconds,
                objective=context["objective"], data=context["seeds"][str(seed)]))
            return dict(root=str(root), candidate=candidates[key], evaluation=identity.digest,
                        seed=seed, epochs=plan.epochs, context=context)

        try:
            with controller_deadline(setup_end):
                for row in ledger.history():
                    phase, key, seed = row["phase"], row["candidate"], row["seed"]
                    outcome = json.loads(row["outcome"])
                    request = request_for(key, seed)
                    if row["evaluation"] != request["evaluation"] or outcome["state"] not in ("COMPLETE", "FAILED"):
                        raise SearchHold("HOLD: inconsistent search history")
                    if outcome["state"] == "COMPLETE":
                        objective.verify(request, outcome)
                    past[phase, key, seed] = outcome
        except TimeoutError:
            if not terminal:
                ledger.stop("HOLD")
            raise
        except Exception:
            ledger.stop("HOLD")
            raise
        if ledger.campaign()["state"] != "ACTIVE":
            return ledger.summary()

        def evaluate(phase, key, seed, cutoff):
            prior = past.get((phase, key, seed))
            if prior is not None:
                return prior
            deadline = clock() + grant
            if deadline > cutoff:
                return None
            request = request_for(key, seed)
            evaluation = request["evaluation"]
            token = ledger.issue(evaluation, phase, key, seed, deadline)
            try:
                outcome = supervise(objective, request, deadline)
                if outcome["state"] == "COMPLETE" and getattr(strategy, "requires_verified_scores", False):
                    with controller_deadline(deadline):
                        objective.verify(request, outcome)
            except BaseException as error:
                ledger.tell(evaluation, token, dict(state="HOLD", detail=f"{type(error).__name__}: {error}"[:500]))
                raise
            ledger.tell(evaluation, token, outcome)
            if outcome["state"] == "HOLD":
                raise SearchHold(outcome["detail"])
            past[phase, key, seed] = outcome
            return outcome

        scores, visited = {}, set()
        previous_order = list(dict.fromkeys(k for phase, k, seed in past if phase == "search"))
        intents = ledger.generations()
        if len(previous_order) > len(intents):
            ledger.stop("HOLD")
            raise SearchHold("HOLD: dispatch has no durable proposal intent")
        validating = any(phase == "validation" for phase, _, _ in past)
        exhausted = False
        for position in range(plan.candidate_limit):
            if position < len(intents):
                key, token = intents[position]["candidate"], intents[position]["token"]
                if key is not None and hasattr(strategy, "replay_ask"):
                    try:
                        trace = json.loads(intents[position]["sampler_trace"])
                        strategy, _ = strategy_call(strategy, "replay_ask", (token, key, trace),
                                                     min(search_end, clock() + grant))
                    except Exception:
                        ledger.stop("HOLD")
                        raise
            else:
                if validating or len(visited) == len(candidates):
                    break
                # Leave a full evaluation grant available even if sampling takes time.
                now = clock()
                ask_end = min(now + grant, search_end - len(plan.seeds) * grant)
                if now >= ask_end:
                    break
                token = ledger.begin_ask(position, ask_end)
                try:
                    strategy, key = strategy_call(strategy, "ask_for", (token,), ask_end)
                    if key is not None and (key not in candidates or key in visited):
                        raise SearchHold("HOLD: duplicate or invalid proposal")
                    ledger.finish_ask(token, key, getattr(strategy, "proposal_trace", None))
                except BaseException:
                    # The sampler may already have created a trial with this token.
                    ledger.stop("HOLD")
                    raise
            if key is None:
                if position < len(previous_order):
                    ledger.stop("HOLD")
                    raise SearchHold("HOLD: premature exhaustion during replay")
                exhausted = True
                break
            if (key not in candidates or key in visited or
                    position < len(previous_order) and key != previous_order[position]):
                ledger.stop("HOLD")
                raise SearchHold("HOLD: duplicate, invalid or inconsistent proposal")
            outcomes = []
            for seed in plan.seeds:
                if validating and ("search", key, seed) not in past:
                    break
                result = evaluate("search", key, seed, search_end)
                if result is None:
                    break
                outcomes.append(result)
            if len(outcomes) < len(plan.seeds):
                ledger.stop("HOLD")
                raise SearchHold("HOLD: generated candidate has an incomplete evaluation block")
            try:
                tell_end = min(search_end, clock() + grant)
                external = not local_random(strategy)
                delivered = position < len(intents) and intents[position]["tell_finished"] is not None
                if external and not delivered:
                    ledger.external_tell(token, complete=False)
                method = "restore_for" if delivered else "tell_for"
                strategy, _ = strategy_call(strategy, method, (token, key, outcomes), tell_end)
                if external and not delivered:
                    ledger.external_tell(token, complete=True)
            except (TimeoutError, SearchHold):
                ledger.stop("HOLD")
                raise
            visited.add(key)
            if all(r["state"] == "COMPLETE" for r in outcomes):
                scores[key] = mean(r["score"] for r in outcomes)
        if exhausted or len(visited) == len(candidates):
            reason = "SPACE_EXHAUSTED"
        elif len(visited) >= plan.candidate_limit:
            reason = "CANDIDATE_LIMIT"
        else:
            reason = "SEARCH_BUDGET"
        if scores:
            sign = 1 if plan.direction == "min" else -1
            incumbent = min(scores, key=lambda key: (sign * scores[key], key))
            if any(key != incumbent for phase, key, seed in past if phase == "validation"):
                ledger.stop("HOLD")
                raise SearchHold("HOLD: recorded incumbent differs from replay")
            if clock() + grant <= end:
                try:
                    with controller_deadline(search_end):
                        for seed in plan.seeds:
                            objective.verify(request_for(incumbent, seed), past["search", incumbent, seed])
                except Exception:
                    ledger.stop("HOLD")
                    raise
            for seed in plan.validation_seeds:
                result = evaluate("validation", incumbent, seed, end)
                if result is None:
                    reason += "/VALIDATION_BUDGET"
                    break
                if result["state"] != "COMPLETE":
                    reason += "/VALIDATION_FAILED"
                    break
        else:
            reason += "/NO_INCUMBENT"
        ledger.stop(reason)
        return ledger.summary()


def main():
    """Run an explicitly configured local CPU search; no implicit workload or budget."""
    import argparse
    from pathlib import Path
    from .config import ExperimentConfig
    from .search_space import Space
    from .search_trainer import TrainerObjective
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="JSON with space, plan, trainer, data_seed, metric and optional strategy")
    parser.add_argument("directory", type=Path, help="new directory under experiments")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if set(spec) - {"strategy"} != {"space", "plan", "trainer", "data_seed", "metric"}:
        parser.error("Expected space, plan, trainer, data_seed, metric and optional strategy")
    plan = Plan(**spec["plan"])
    factory = select_strategy(spec.get("strategy", {"name": "random"}), plan)
    result = run_search(args.directory, Space(**spec["space"]), plan,
                        TrainerObjective(ExperimentConfig.from_dict(spec["trainer"]),
                                         spec["data_seed"], spec["metric"]), resume=args.resume,
                        strategy_factory=factory)
    print(json.dumps(result, allow_nan=False))


def select_strategy(options, plan):
    if options == {"name": "random"}:
        return SeededRandom
    if (isinstance(options, dict) and options.get("name") == "tpe"
            and set(options) in ({"name", "startup_trials"}, {"name", "startup_trials", "max_draws"})):
        from .search_tpe import tpe_factory
        return tpe_factory(plan, startup_trials=options["startup_trials"], max_draws=options.get("max_draws", 16))
    raise ValueError("Expected random or tpe with startup_trials and optional max_draws")


if __name__ == "__main__":
    main()
