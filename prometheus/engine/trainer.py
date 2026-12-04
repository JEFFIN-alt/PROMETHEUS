"""A single-process training engine; no search or orchestration."""
from dataclasses import asdict
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
import torchvision
from ..config import ExperimentConfig
from ..memory.publications import registered_selection
from ..memory.canonical import canonical
from ..memory.session import ResearchSession
from ..execution import LocalExecutionBackend
from ..guardian.resources import ResourceMonitor, nvidia_snapshot, resource_snapshot
from ..reproducibility import seed_everything
from .publication import ArtifactIntegrityError, Checkpoints, CommitOutcomeUnknown, capture_state
from .restoration import restore_cpu_latest
from .data import DATASET_ADAPTERS, build_loaders
from .model import parameter_count, resolve_model
from .store import LocalArtifactStore
from .task import TASKS

logger = logging.getLogger("prometheus")


def _phase(model, loader, optimizer, device, deadline, monitor, task):
    training = optimizer is not None
    model.train(training)
    metrics = task.new_metrics()
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for inputs, targets in loader:
            if time.perf_counter() >= deadline:
                raise TimeoutError("Experiment training/validation time budget exhausted")
            task.validate_batch(inputs, targets)
            inputs, targets = task.move_batch(inputs, targets, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            task.validate_output(logits, targets)
            loss = task.loss(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            if training:
                loss.backward()
                optimizer.step()
            task.accumulate(metrics, logits, targets, loss)
            monitor.sample()
    return task.finalize(metrics)


def final_probes(build_model, model, data, device, latest, best):
    # Probe only validation members. Direct collation leaves both production samplers untouched.
    import random
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []), torch.inference_mode():
            dataset = data.validation.dataset
            inputs, _ = data.validation.collate_fn([dataset[i] for i in range(min(8, len(dataset)))])
            model.eval()
            expected = model(inputs.to(device)).cpu()
            checks = {}
            for name, payload in (("latest", latest), ("best", best)):
                restored = build_model().cpu().eval()
                layout = restored.state_dict()
                if set(layout) != set(payload["model"]) or any(
                        val.shape != payload["model"][k].shape or val.dtype != payload["model"][k].dtype
                        or val.layout != payload["model"][k].layout for k,val in layout.items()):
                    raise ValueError("Checkpoint model parameters or buffers differ from factory")
                restored.load_state_dict(payload["model"], strict=True)
                actual = restored(inputs.cpu())
                if not torch.isfinite(actual).all() or (name == "latest" and
                        not torch.allclose(actual, expected, rtol=1e-4, atol=1e-5)):
                    raise ValueError("Reloaded checkpoint prediction probe failed")
                checks[name] = {"passed": True, "epoch": payload["epoch"], "checkpoint": payload["publication"]["id"],
                                "comparison": "allclose" if name == "latest" else "finite", "rtol": 1e-4, "atol": 1e-5}
            return checks
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def run_experiment(config: ExperimentConfig, *, adapters=None, models=None,
                   backend=None, store_factory=LocalArtifactStore, memory_root=None,
                   repetition=None, repetition_reason=None, pause_after_epoch=None, resume_run=None):
    if (resume_run is not None or pause_after_epoch is not None) and (
            config.device != "cpu" or config.num_workers != 0):
        raise ValueError("Operator pause and resume require explicit CPU and zero loader workers")
    if pause_after_epoch is not None and (
            type(pause_after_epoch) is not int or not 1 <= pause_after_epoch < config.epochs):
        raise ValueError("Pause requires a positive nonfinal epoch")
    if config.task not in TASKS:
        raise ValueError(f"Unknown task: {config.task}")
    from ..recovery import investigate_startup
    investigate_startup(ResearchSession(memory_root))
    if config.device != "cpu" and not (type(backend) is LocalExecutionBackend and backend.supervised_worker):
        if backend is not None and type(backend) is not LocalExecutionBackend:
            raise ValueError("GPU execution requires the local supervised backend")
        if adapters is not None or models is not None or store_factory is not LocalArtifactStore:
            raise ValueError("Local GPU supervision requires registered importable components")
        request = {"config": config.as_dict(), "memory_root": str(ResearchSession(memory_root).root),
                   "repetition": repetition, "repetition_reason": repetition_reason}
        with tempfile.TemporaryFile(mode="w+") as output:
            completed = subprocess.run([sys.executable, "-B", "-m", "prometheus.gpu_scope"],
                                       input=json.dumps(request), text=True, stdout=output)
            if completed.returncode:
                raise RuntimeError("Local GPU supervisor stopped; inspect worker and reservation evidence")
            output.seek(0)
            return json.load(output)
    model_family = resolve_model(config.model_family, models)
    backend = LocalExecutionBackend() if backend is None else backend
    return backend.run(config, lambda device, capabilities, output: _run_local_worker(
        config, device, capabilities, output, model_family, adapters, store_factory(output),
        ResearchSession(memory_root), type(backend).__qualname__, repetition, repetition_reason,
        pause_after_epoch, resume_run))


def _run_local_worker(config, device, capabilities, output, model_family, adapters, store,
                      session, backend_name, repetition, repetition_reason, pause_after_epoch=None, resume_run=None):
    run_started = time.perf_counter()
    paused_mode = pause_after_epoch is not None or resume_run is not None
    if paused_mode:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        start_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        limit_ns = int(config.max_seconds * 1_000_000_000)
        budget = {"boot": boot, "start_ns": start_ns, "limit_ns": limit_ns}
    result = {"schema_version": 1, "status": "incomplete", "phase": "setup", "config": config.as_dict(), "device": str(device),
              "history": [], "official_test_used": None,
              "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                           "torchvision": str(torchvision.__version__), "numpy": np.__version__,
                           "cuda_runtime": torch.version.cuda},
              "limitations": ["No claim of exact deterministic checkpoint resumption",
                              "RAM measurements are WSL-visible and sampled",
                              "Time budget checked between batches; not a hard process deadline"]}
    result["hardware"] = {"capabilities": asdict(capabilities),
                          "profile": config.hardware_profile.as_dict(),
                          "advisory_budgets": {"ram_bytes": config.hardware_profile.ram_budget_bytes,
                                               "gpu_memory_bytes": config.hardware_profile.gpu_memory_budget_bytes},
                          "enforced_controls": {"training_time_seconds_between_batches": config.max_seconds,
                                                "minimum_free_disk_bytes_at_admission": config.minimum_free_disk_mb * 1024**2,
                                                "local_concurrent_gpu_experiments": 1,
                                                "synthetic_tensor_estimate_limit_bytes": config.setup_allocation_limit_bytes}}
    file_handler = None
    monitor = None
    primary = None
    final_committed = False
    unknown = False
    previous_log_level = logger.level
    try:
        store.write_record("result", result)
        store.write_record("config", config.as_dict())
        file_handler = logging.FileHandler(output / "run.log", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(file_handler)
        logger.setLevel(logging.INFO)
        seed_everything(config.seed, config.cpu_threads, cpu_only=device.type == "cpu")
        monitor = ResourceMonitor(output, device)
        result["resources_before"] = resource_snapshot(output, device)
        result["nvidia_before"] = nvidia_snapshot() if device.type == "cuda" else None
        data = build_loaders(config) if adapters is None else build_loaders(config, adapters)
        result["official_test_used"] = data.split["official_test_used"]
        store.write_record("split", data.split)
        metadata = data.metadata.as_dict()
        store.write_record("dataset", metadata)
        task = TASKS[config.task](data.metadata.inputs, data.metadata.targets)
        model_spec = {"family": config.model_family, "version": model_family.version}
        result.update(dataset_metadata=metadata, model=model_spec,
                      task={"id": config.task, "version": task.version},
                      selection={"metric": task.selection_metric, "direction": task.selection_direction})

        def build_model():
            return model_family.factory(config, data.metadata.inputs, data.metadata.targets)
        result["split_sha256"] = data.split["split_sha256"]
        result["training_samples"] = len(data.training.dataset)
        result["validation_samples"] = len(data.validation.dataset)
        model = build_model().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                      weight_decay=config.weight_decay)
        adapter = (DATASET_ADAPTERS if adapters is None else adapters)[config.dataset]
        components = {"adapter": type(adapter), "model": model_family.factory,
                      "model_parameters": model_family.parameters, "task": type(task)}
        architecture = {**model_spec, "parameters": model_family.parameters(config),
                        "input": metadata["inputs"], "targets": metadata["targets"],
                        "parameter_layout": [[name, list(value.shape), str(value.dtype)]
                                             for name, value in model.named_parameters()]}
        def restore(run):
            nonlocal budget
            parent, evidence = session.repo.paused_attempt(run)
            previous = json.loads(evidence)
            prior = previous.get("pause_budget", {})
            if (previous.get("phase") != "paused" or previous.get("termination_reason") != "operator_pause"
                    or prior.get("boot") != boot or type(prior.get("start_ns")) is not int
                    or not 0 < prior["start_ns"] <= start_ns or prior.get("limit_ns") != limit_ns):
                session.repo.hold_dispatch("Uncertain paused attempt resource accounting")
                raise ValueError("HOLD: incompatible paused attempt or uncertain budget")
            budget = prior
            ck = Checkpoints(session.repo, config.publication_policy)
            try:
                progress = restore_cpu_latest(ck, run, session.ids.resume.digest, config, model, optimizer, data)
            except ArtifactIntegrityError as error:
                session.repo.hold_dispatch("Committed artifact damage; store and budget review required",
                                           scope={"run": run, "attempt": parent, "checkpoint": error.checkpoint})
                session.repo.fail_paused_integrity(run, parent, error.checkpoint,
                                                   time.clock_gettime_ns(time.CLOCK_BOOTTIME) - prior["start_ns"])
                raise
            except (ValueError, OSError) as error:
                session.repo.hold_dispatch("Authoritative checkpoint or runtime contract requires review")
                raise
            if pause_after_epoch is not None and pause_after_epoch <= progress["epoch"]:
                raise ValueError("Requested pause must follow the committed epoch")
            history = previous["history"]
            if len(history) != progress["epoch"]:
                session.repo.hold_dispatch("Paused history length differs from authoritative progress")
                raise ValueError("Paused history differs from committed progress")
            cursor = progress["latest"]
            for epoch in range(progress["epoch"], 0, -1):
                row = ck.records.record(cursor)
                if row["state"] != "COMMITTED":
                    session.repo.hold_dispatch("Invalid paused checkpoint lineage")
                    raise ValueError("Paused lineage includes an uncommitted checkpoint")
                doc = json.loads(row["intent"])
                metrics = history[epoch-1]
                rows = task.publication_metrics(config.task, metrics["training"], metrics["validation"])
                rows.sort(key=lambda m: (m["partition"], m["metric"], m["version"]))
                if (doc["identity"]["run"] != run or metrics["epoch"] != epoch or doc["epoch"] != epoch
                        or canonical(rows) != canonical(doc["metrics"])):
                    session.repo.hold_dispatch("Paused history or lineage inconsistent")
                    raise ValueError("Paused history or lineage mismatch")
                cursor = doc["parent"]
            if cursor is not None:
                session.repo.hold_dispatch("Invalid paused genesis")
                raise ValueError("Paused lineage does not end at genesis")
            if time.clock_gettime_ns(time.CLOCK_BOOTTIME) >= budget["start_ns"] + limit_ns:
                raise TimeoutError("Cumulative pause and recovery time budget exhausted")
            result["history"] = history
            return parent, progress["latest"]

        result["memory"] = session.start(
            config, data, components, architecture, task.scientific_spec(), {
                "id": "torch.optim.AdamW", "defaults": {
                    **optimizer.defaults, "lr": float(config.learning_rate),
                    "weight_decay": float(config.weight_decay)}},
            result["versions"], device, capabilities, backend_name, output, repetition, repetition_reason,
            resume_run, restore)
        result["parameters"] = parameter_count(model)
        result["estimated_float32_parameter_bytes"] = result["parameters"] * 4
        checkpoints = Checkpoints(session.repo, config.publication_policy)
        scientific = session.ids.experiment.payload()
        selection = registered_selection(scientific["task"])
        result["publications"] = []
        progress = checkpoints.records.progress(session.owner.run_id)
        def final_check(latest, best):
            session.verify(data)
            checks = final_probes(build_model, model, data, device, latest, best)
            result["checkpoint_validation"] = checks
            return {"checkpoint_validation": checks, "history": result["history"],
                    "source": session.ids.source.digest, "dataset": session.ids.dataset.digest,
                    "termination_reason": "requested_epochs_completed"}

        history = result["history"]
        result.update(status="running", phase="training")
        store.write_record("result", result)
        train_started = time.perf_counter()
        result["setup_seconds"] = train_started - run_started
        deadline = train_started + config.max_seconds
        if paused_mode:
            result["pause_budget"] = budget
            remaining_ns = budget["start_ns"] + limit_ns - time.clock_gettime_ns(time.CLOCK_BOOTTIME)
            deadline = train_started + remaining_ns / 1_000_000_000
        for epoch in range(progress["epoch"] + 1, config.epochs + 1):
            epoch_started = time.perf_counter()
            train = _phase(model, data.training, optimizer, device, deadline, monitor, task)
            validation = _phase(model, data.validation, None, device, deadline, monitor, task)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            metrics = {"epoch": epoch, "training": train, "validation": validation,
                       "training_validation_seconds": time.perf_counter() - epoch_started}
            history.append(metrics)
            rows = task.publication_metrics(config.task, train, validation)
            request = dict(epoch=epoch, step=progress["step"] + len(data.training),
                           parent=progress["latest"], revision=progress["revision"], best=progress["best"],
                           metrics=rows, selection=selection, final=epoch == config.epochs)
            state = capture_state(model, optimizer, data, device, config, scientific)
            doc, observations = checkpoints.publish(session.owner, request, state, final_check)
            final_committed = doc["final"]
            result["publications"].append({"id": doc["id"], **observations})
            progress = dict(step=doc["step"], latest=doc["id"], best=doc["best"], revision=epoch)
            try:
                for name in ("latest", "best"):
                    store.write_record(name, {"version": 1, "run": session.owner.run_id,
                                              "checkpoint": progress[name], "revision": epoch})
            except Exception as error:
                result.setdefault("view_errors", []).append(str(error))
                checkpoints.observe({"run_id": session.owner.run_id, "attempt_id": session.owner.attempt_id,
                                     "id": doc["id"], "operation_id": doc["operation_id"]},
                                    "checkpoint view error", "references", error)
            logger.info("epoch=%s training=%s validation=%s", epoch, train, validation)
            if epoch == pause_after_epoch:
                result["training_validation_checkpoint_seconds"] = time.perf_counter() - train_started
                result.update(status="interrupted", phase="paused", termination_reason="operator_pause")
                return result
            if not final_committed:
                store.write_record("result", result)
        result["training_validation_checkpoint_seconds"] = time.perf_counter() - train_started
        result.update(status="completed", phase="finished")
        result["termination_reason"] = "requested_epochs_completed"
    except CommitOutcomeUnknown as error:
        primary, unknown = error, True
        result.update(status="unknown", termination_reason="checkpoint_commit_outcome_unknown", error=str(error))
        raise
    except KeyboardInterrupt as error:
        primary = error
        result["status"] = "interrupted"
        result["termination_reason"] = "keyboard_interrupt"
        logger.warning("Experiment interrupted")
        raise
    except Exception as error:
        primary = error
        result["status"] = "interrupted" if isinstance(error, TimeoutError) else "failed"
        result["termination_reason"] = type(error).__name__
        result["error"] = str(error)
        logger.exception("Experiment stopped")
        raise
    finally:
        result["run_wall_seconds"] = time.perf_counter() - run_started
        try:
            if monitor is not None:
                result["resource_monitor"] = monitor.finish()
            if monitor is not None:
                measured = result["resource_monitor"]
                ram = config.hardware_profile.ram_budget_bytes
                vram = config.hardware_profile.gpu_memory_budget_bytes
                allocated = measured["peak_cuda_allocated_bytes"]
                result["hardware"]["advisory_budget_comparison"] = {
                    "sampled_process_rss_exceeded": measured["peak_process_rss_bytes_sampled"] > ram if ram is not None else None,
                    "peak_cuda_allocated_exceeded": allocated > vram if vram is not None and allocated is not None else None,
                }
            result["resources_after"] = resource_snapshot(output, device)
            result["nvidia_after"] = nvidia_snapshot() if device.type == "cuda" else None
        except Exception as error:
            result["resource_reporting_error"] = str(error)
            logger.warning("Final resource report unavailable: %s", error)
        try:
            store.write_record("result", result)
            if not final_committed and not unknown:
                session.finish(result)
        except Exception as reporting:
            failure = {
                "schema_version": 1, "status": "completed" if final_committed else ("failed" if primary is None else result["status"]),
                "phase": result["phase"], "primary": {
                    "type": type(primary if primary is not None else reporting).__name__,
                    "message": str(primary if primary is not None else reporting),
                },
                "reporting_error": {"type": type(reporting).__name__, "message": str(reporting)},
            }
            logger.error("Could not persist final experiment result: %s", reporting)
            try:
                store.write_record("failure", failure)
            except Exception as fallback_error:
                logger.error("Could not persist secondary failure record: %s", fallback_error)
            try:
                if not final_committed and not unknown:
                    session.finish({**result, "status": failure["status"],
                                    "termination_reason": failure["primary"]["type"]})
            except Exception as secondary:
                logger.error("Could not persist terminal MEMORY state: %s", secondary)
            if final_committed:
                result.setdefault("view_errors", []).append(str(reporting))
            elif primary is None:
                raise
        finally:
            session.close()
            logger.setLevel(previous_log_level)
            if file_handler is not None:
                logger.removeHandler(file_handler)
                try:
                    file_handler.close()
                except Exception as cleanup_error:
                    logger.error("Could not close run log: %s", cleanup_error)
    return result
