"""Sequential R2-A controller. All wall-time limits are explicit seconds."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import shutil
import signal
from statistics import mean
from typing import Protocol

from .gpu_scope import clock

# Include CLI startup and scientific-library imports in a newly opened budget.
_cli_start = clock() if __name__ == "__main__" else None

from .memory.canonical import Record
from .memory.search_history import SearchHistory, SearchHold
from .search_space import SeededRandom, positive
from .storage_budget import FILE_LIMIT, RECEIPT_BYTES, job_grant, size, validation_reserve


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
    validation_epochs: int | None = None
    validation_trial_seconds: int | None = None
    storage_limit_bytes: int | None = None
    finalists: int = 1
    output_limit_bytes: int | None = None

    def __post_init__(self):
        seeds = (*self.seeds, *self.validation_seeds)
        required_val = (3 if self.finalists == 2 else len(self.validation_seeds)) * self.seconds_for("validation")
        if (not self.seeds or not self.validation_seeds or len(set(seeds)) != len(seeds)
                or any(type(s) is not int or not 0 <= s < 2**32 for s in (*seeds, self.search_seed))
                or not all(map(positive, (self.epochs, self.total_seconds, self.trial_seconds,
                                          self.reserve_seconds, self.candidate_limit)))
                or any(value is not None and not positive(value)
                       for value in (self.validation_epochs, self.validation_trial_seconds, self.storage_limit_bytes))
                or type(self.finalists) is not int or self.finalists not in (1, 2)
                or (self.output_limit_bytes is not None and
                    (not positive(self.output_limit_bytes) or self.storage_limit_bytes is None
                     or self.output_limit_bytes > self.storage_limit_bytes or self.finalists != 2))
                or (self.finalists == 2 and len(self.validation_seeds) != 2)
                or self.reserve_seconds < required_val
                or self.reserve_seconds >= self.total_seconds or self.direction not in ("min", "max")):
            raise ValueError("Invalid seed, fidelity, direction or shared time budget")

    def seconds_for(self, phase):
        if phase == "validation" and self.validation_trial_seconds is not None:
            return self.validation_trial_seconds
        return self.trial_seconds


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
    if hasattr(objective, "supervise"):
        return objective.supervise(request, deadline)
    monitor = None
    if "storage_ceiling" in request:
        def monitor():
            check_storage_ceiling(request)
    return _supervise(_worker, (objective, request), deadline, monitor)


def check_storage_ceiling(request):
    if (size(Path(request["root"])) + FILE_LIMIT > request["storage_ceiling"]
            or shutil.disk_usage(request["root"]).free < (2 << 30) + request["storage_reserve"]):
        raise SearchHold("HOLD: campaign storage budget exceeded")


def _owned_worker(pipe, parent, target, args, deadline):
    import ctypes
    # Arm the Linux parent-death signal before either training or sampler side effects.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        return
    target(pipe, *args, deadline)


def _supervise(target, args, deadline, monitor=None):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_owned_worker, args=(writer, os.getpid(), target, args, deadline))
    try:
        proc.start()
        writer.close()
        while True:
            remaining = (deadline - clock()) / 1e9
            if remaining <= 0:
                raise SearchHold("HOLD: worker time budget expired")
            if reader.poll(min(0.5, remaining) if monitor else remaining):
                break
            if monitor:
                monitor()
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


@contextmanager
def file_ceiling():
    original = resource.getrlimit(resource.RLIMIT_FSIZE)
    soft = FILE_LIMIT if original[0] == resource.RLIM_INFINITY else min(original[0], FILE_LIMIT)
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, original[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, original)


def validation_storage_reserve(plan, remaining=None):
    if remaining is None:
        remaining = 3 if plan.finalists == 2 else len(plan.validation_seeds)
    return validation_reserve(plan.validation_epochs or plan.epochs, remaining)


def has_storage(root, limit, epochs, external_receipts, *, reserve=0):
    grant = job_grant(epochs) + reserve
    return (size(Path(root)) + external_receipts * RECEIPT_BYTES + grant <= limit
            and shutil.disk_usage(root).free >= (2 << 30) + grant)


def admit_storage(root, limit, epochs, external_receipts, *, reserve=0):
    # Allow the search ledger, rollback journal and protected validation reserve.
    if not has_storage(root, limit, epochs, external_receipts, reserve=reserve):
        raise SearchHold("HOLD: insufficient campaign storage grant")


def run_search(root, space, plan, objective: Objective, *, resume=False, strategy_factory=SeededRandom,
               arm_start=None, campaign_deadline=None):
    """Create a fresh search directory, or explicitly reopen its original budget."""
    bounded = plan.storage_limit_bytes is not None
    with (file_ceiling() if bounded else nullcontext()), SearchHistory.open(
            root, resume=resume, started=_cli_start if arm_start is None else arm_start, defer_receipts=True) as ledger:
        campaign = ledger.campaign()
        if arm_start is not None and campaign["start"] != arm_start:
            raise SearchHold("HOLD: arm origin differs from campaign authorization")
        seconds = plan.total_seconds
        if resume:
            frozen = json.loads(campaign["spec"])
            frozen_plan = frozen["plan"]
            seconds = frozen_plan["total_seconds"]
            if (plan.total_seconds != seconds
                    or plan.reserve_seconds != frozen_plan["reserve_seconds"]
                    or plan.trial_seconds != frozen_plan["trial_seconds"]
                    or plan.validation_epochs != frozen_plan.get("validation_epochs")
                    or plan.validation_trial_seconds != frozen_plan.get("validation_trial_seconds")
                    or list(plan.seeds) != frozen_plan["seeds"]
                    or list(plan.validation_seeds) != frozen_plan["validation_seeds"]
                    or plan.finalists != frozen_plan.get("finalists", 1)):
                raise SearchHold("HOLD: frozen search budget differs")
            if plan.storage_limit_bytes != frozen_plan.get("storage_limit_bytes"):
                raise SearchHold("HOLD: frozen storage budget differs")
        end = campaign["start"] + seconds * 10**9
        search_end = end - plan.reserve_seconds * 10**9
        grant = plan.trial_seconds * 10**9
        terminal = resume and campaign["ended"] is not None
        limit = plan.storage_limit_bytes
        switched = ledger.validation_start(campaign) if resume and bounded else None
        validation_end = min(end, switched + plan.reserve_seconds * 10**9) if switched is not None else end
        # An explicit terminal readback has a fresh inspection timeout and no dispatch authority.
        setup_end = clock() + seconds * 10**9 if terminal else search_end
        if terminal and campaign_deadline is not None:
            setup_end = min(setup_end, campaign_deadline)
        try:
            if switched is not None and not terminal:
                setup_end = validation_end
            elif resume and not bounded and not terminal and plan.validation_epochs is not None:
                # During validation, replay may use time released by completed validation grants.
                with controller_deadline(end):
                    completed_validation = sum(row["phase"] == "validation" for row in ledger.history())
                    validation_grant = plan.seconds_for("validation") * 10**9
                    if completed_validation:
                        remaining = max(0, len(plan.validation_seeds) - completed_validation)
                        setup_end = max(search_end, end - remaining * validation_grant)
            with controller_deadline(setup_end):
                ledger.check_database()
                if resume:
                    ledger.bind(frozen)
                    ledger.check_receipts()
                if bounded and not resume:
                    try:
                        admit_storage(root, limit, plan.epochs, 0, reserve=validation_storage_reserve(plan))
                    except (OSError, SearchHold):
                        ledger.stop("HOLD")
                        raise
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
                            plan={key: value for key, value in asdict(plan).items()
                                  if value is not None and not (key == "finalists" and value == 1)},
                            pruning=False)
                if "generations" in campaign.keys():
                    spec.update(version=2, strategy_adapter=[type(strategy).__module__, type(strategy).__qualname__])
                if bounded:
                    spec["phase_budget"] = {"version": 1, "storage_limit_bytes": limit}
                ledger.bind(spec)
        except TimeoutError:
            if not terminal:
                ledger.stop("HOLD")
            raise
        past, dispatches = {}, {}

        def request_for(phase, key, seed):
            epochs = plan.validation_epochs if phase == "validation" and plan.validation_epochs else plan.epochs
            identity = dict(candidate=key, seed=seed, epochs=epochs, trial_seconds=plan.seconds_for(phase),
                            objective=context["objective"], data=context["seeds"][str(seed)])
            if plan.validation_epochs is not None or plan.validation_trial_seconds is not None:
                identity["phase"] = phase
            return dict(root=str(root), candidate=candidates[key],
                        evaluation=Record.make("search-evaluation", identity).digest,
                        seed=seed, epochs=epochs, phase=phase, context=context)

        try:
            with controller_deadline(setup_end):
                for row in ledger.history():
                    phase, key, seed = row["phase"], row["candidate"], row["seed"]
                    outcome = json.loads(row["outcome"])
                    request = request_for(phase, key, seed)
                    request.update(token=row["token"], deadline=row["deadline"])
                    if row["evaluation"] != request["evaluation"] or outcome["state"] not in ("COMPLETE", "FAILED"):
                        raise SearchHold("HOLD: inconsistent search history")
                    if outcome["state"] == "COMPLETE":
                        objective.verify(request, outcome)
                    past[phase, key, seed] = outcome
                    dispatches[phase, key, seed] = request
        except TimeoutError:
            if not terminal:
                ledger.stop("HOLD")
            raise
        except Exception:
            ledger.stop("HOLD")
            raise
        if ledger.campaign()["state"] != "ACTIVE":
            return ledger.summary()

        def evaluate(phase, key, seed, cutoff, *, remaining_validation=None):
            prior = past.get((phase, key, seed))
            if prior is not None:
                return prior
            deadline = clock() + plan.seconds_for(phase) * 10**9
            if bounded and phase == "validation":
                deadline = min(deadline, cutoff)
                if deadline <= clock():
                    return None
            if deadline > cutoff:
                return None
            request = request_for(phase, key, seed)
            evaluation = request["evaluation"]
            if bounded:
                receipts = (ledger.campaign()["issued"] + 1) if context.get("execution", {}).get("device") == "cuda" else 0
                if remaining_validation is not None:
                    remaining = remaining_validation
                elif phase == "validation":
                    remaining = len(plan.validation_seeds) - (plan.validation_seeds.index(seed) + 1)
                else:
                    remaining = None
                reserve = validation_storage_reserve(plan, remaining)
                request["storage_ceiling"] = limit - reserve - receipts * RECEIPT_BYTES
                if plan.output_limit_bytes is not None:
                    held = (3 if remaining is None else remaining) * (32 << 20)
                    request["storage_ceiling"] = min(request["storage_ceiling"],
                        plan.output_limit_bytes - held - receipts * RECEIPT_BYTES)
                request["storage_reserve"] = reserve
                try:
                    with controller_deadline(deadline):
                        admit_storage(root, limit, request["epochs"], receipts, reserve=reserve)
                        if plan.output_limit_bytes is not None:
                            check_storage_ceiling(request)
                except (OSError, SearchHold, TimeoutError):
                    ledger.stop("HOLD")
                    raise
            token = ledger.issue(evaluation, phase, key, seed, deadline)
            request.update(token=token, deadline=deadline)
            try:
                outcome = supervise(objective, request, deadline)
                if bounded:
                    check_storage_ceiling(request)
                if outcome["state"] == "COMPLETE" and (getattr(strategy, "requires_verified_scores", False)
                        or getattr(objective, "requires_verified_scores", False)):
                    with controller_deadline(deadline):
                        objective.verify(request, outcome)
            except BaseException as error:
                ledger.tell(evaluation, token, dict(state="HOLD", detail=f"{type(error).__name__}: {error}"[:500]))
                raise
            ledger.tell(evaluation, token, outcome)
            if outcome["state"] == "HOLD":
                raise SearchHold(outcome["detail"])
            past[phase, key, seed] = outcome
            dispatches[phase, key, seed] = request
            return outcome

        scores, visited = {}, set()
        previous_order = list(dict.fromkeys(k for phase, k, seed in past if phase == "search"))
        intents = ledger.generations()
        if len(previous_order) > len(intents):
            ledger.stop("HOLD")
            raise SearchHold("HOLD: dispatch has no durable proposal intent")
        validating = switched is not None or any(phase == "validation" for phase, _, _ in past)
        exhausted = False
        storage_exhausted = False
        for position in range(plan.candidate_limit):
            if position < len(intents):
                key, token = intents[position]["candidate"], intents[position]["token"]
                if key is not None and hasattr(strategy, "replay_ask"):
                    try:
                        trace = json.loads(intents[position]["sampler_trace"])
                        strategy, _ = strategy_call(strategy, "replay_ask", (token, key, trace),
                                                     min(setup_end, clock() + grant))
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
                if bounded:
                    receipts = (ledger.campaign()["issued"] + 1) if context.get("execution", {}).get("device") == "cuda" else 0
                    try:
                        with controller_deadline(ask_end):
                            if not has_storage(root, limit, plan.epochs, receipts,
                                               reserve=validation_storage_reserve(plan)):
                                storage_exhausted = True
                                break
                    except (OSError, TimeoutError):
                        ledger.stop("HOLD")
                        raise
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
                tell_end = min(setup_end, clock() + grant)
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
        elif storage_exhausted:
            reason = "STORAGE_BUDGET"
        else:
            reason = "SEARCH_BUDGET"
        if 0 < len(scores) < plan.finalists:
            reason += "/INSUFFICIENT_FINALISTS"
        elif scores:
            sign = 1 if plan.direction == "min" else -1
            finalists = sorted(scores, key=lambda key: (sign * scores[key], key))[:plan.finalists]
            if plan.finalists == 1:
                if any(key != finalists[0] for phase, key, seed in past if phase == "validation"):
                    ledger.stop("HOLD")
                    raise SearchHold("HOLD: recorded incumbent differs from replay")
            else:
                select_seed, confirm_seed = plan.validation_seeds
                if any(key not in finalists for phase, key, seed in past
                       if phase == "validation" and seed == select_seed):
                    ledger.stop("HOLD")
                    raise SearchHold("HOLD: recorded finalist differs from replay")
            if not validating and (bounded or clock() + plan.seconds_for("validation") * 10**9 <= end):
                try:
                    with controller_deadline(search_end):
                        for candidate in finalists:
                            for seed in plan.seeds:
                                key = "search", candidate, seed
                                objective.verify(dispatches[key], past[key])
                except Exception:
                    ledger.stop("HOLD")
                    raise
            if plan.finalists == 1:
                incumbent = finalists[0]
                for seed in plan.validation_seeds:
                    if bounded and switched is None:
                        switched = ledger.enter_validation()
                        validation_end = min(end, switched + plan.reserve_seconds * 10**9)
                    result = evaluate("validation", incumbent, seed, validation_end)
                    if result is None:
                        reason += "/VALIDATION_BUDGET"
                        break
                    if result["state"] != "COMPLETE":
                        reason += "/VALIDATION_FAILED"
                        break
            else:
                select_seed, confirm_seed = plan.validation_seeds
                selection_scores = {}
                for idx, candidate in enumerate(finalists):
                    if bounded and switched is None:
                        switched = ledger.enter_validation()
                        validation_end = min(end, switched + plan.reserve_seconds * 10**9)
                    result = evaluate("validation", candidate, select_seed, validation_end,
                                      remaining_validation=len(finalists) - idx)
                    if result is None:
                        reason += "/VALIDATION_BUDGET"
                        break
                    if result["state"] == "COMPLETE":
                        selection_scores[candidate] = result["score"]
                else:
                    if len(selection_scores) != plan.finalists:
                        reason += "/VALIDATION_FAILED"
                    else:
                        winner = min(selection_scores, key=lambda k: (sign * selection_scores[k], k))
                        if any(k != winner for phase, k, s in past
                               if phase == "validation" and s == confirm_seed):
                            ledger.stop("HOLD")
                            raise SearchHold("HOLD: recorded confirmation winner differs from replay")
                        result = evaluate("validation", winner, confirm_seed, validation_end,
                                          remaining_validation=0)
                        if result is None:
                            reason += "/VALIDATION_BUDGET"
                        elif result["state"] != "COMPLETE":
                            reason += "/VALIDATION_FAILED"
        else:
            reason += "/NO_INCUMBENT"
        ledger.stop(reason)
        return ledger.summary()


def main():
    """Run an explicitly configured search with a local time budget."""
    import argparse
    from pathlib import Path
    from .config import ExperimentConfig
    from .search_space import Space
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="JSON with space, plan, trainer, data_seed, metric and optional strategy")
    parser.add_argument("directory", type=Path, help="new directory under experiments")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--kaggle-gpu", metavar="GPU_UUID")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if set(spec) - {"strategy"} != {"space", "plan", "trainer", "data_seed", "metric"}:
        parser.error("Expected space, plan, trainer, data_seed, metric and optional strategy")
    plan = Plan(**spec["plan"])
    if args.kaggle_gpu:
        if spec["trainer"].get("device") != "cuda":
            parser.error("--kaggle-gpu requires trainer.device=cuda")
        from .search_cuda import configure
        with controller_deadline(_cli_start + (plan.total_seconds - plan.reserve_seconds) * 10**9):
            configure(args.kaggle_gpu)
    elif spec["trainer"].get("device", "auto") != "cpu":
        parser.error("Use trainer.device=cpu or explicitly select a Kaggle GPU")
    from .search_trainer import KaggleTrainerObjective, TrainerObjective
    objective_type = KaggleTrainerObjective if args.kaggle_gpu else TrainerObjective
    factory = select_strategy(spec.get("strategy", {"name": "random"}), plan)
    result = run_search(args.directory, Space(**spec["space"]), plan,
                        objective_type(ExperimentConfig.from_dict(spec["trainer"]),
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
    if (isinstance(options, dict) and options.get("name") == "evolution"
            and set(options) <= {"name", "population_size", "tournament_size", "max_draws"}):
        from .search_evolution import evolution_factory
        return evolution_factory(plan, **{k: v for k, v in options.items() if k != "name"})
    raise ValueError("Invalid random, tpe or evolution strategy configuration")


if __name__ == "__main__":
    main()
