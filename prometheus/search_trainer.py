"""Search objectives backed by the fenced trainer and committed metrics."""
from dataclasses import dataclass, replace
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

from .config import ExperimentConfig, PROJECT_ROOT
from .calibration_data import CalibrationFashion
from .engine.data import DATASET_ADAPTERS, build_loaders, configured_input, split_indices
from .engine.publication import Checkpoints
from .engine.trainer import run_experiment
from .memory.dataset import dataset_record, split_record
from .memory.canonical import canonical
from .memory.repository import SQLiteExperimentStore
from .memory.source import component, source_record


def canonical_model_config(config):
    if config.model_family == "linear":
        return replace(config, channels=ExperimentConfig.channels,
                       hidden_features=ExperimentConfig.hidden_features)
    return config


@dataclass(frozen=True)
class FixedPool:
    """Freeze source generation and train-pool membership across training seeds."""
    data_seed: int

    def load(self, config):
        source = DATASET_ADAPTERS[config.dataset].load(replace(config, seed=self.data_seed))
        if "train_pool" not in source.partition_roles:
            return source
        if set(source.partition_roles) != {"train_pool"}:
            raise ValueError("Mixed train pool requires a registered fixed split")
        _, validation = split_indices(len(source.dataset), config.validation_fraction, self.data_seed)
        roles = ["training"] * len(source.dataset)
        for index in validation:
            roles[index] = "validation"
        return replace(source, partition_roles=tuple(roles))


@dataclass(frozen=True)
class TrainerObjective:
    config: ExperimentConfig
    data_seed: int
    metric: str = "loss"
    device = "cpu"

    def pool_for(self, phase):
        if self.config.dataset == "a_quarter" and phase == "validation":
            return "a_full"
        return self.config.dataset

    def adapters(self, config):
        adapter = CalibrationFashion() if config.dataset in ("a_quarter", "a_full") else FixedPool(self.data_seed)
        return {config.dataset: adapter}

    def contract(self, space, plan):
        cfg = self.config
        if (cfg.device != self.device or cfg.num_workers != 0 or cfg.download
                or tuple(space.shape) != configured_input(cfg).shape or space.classes != cfg.num_classes
                or (self.metric, plan.direction) not in (("loss", "min"), ("accuracy", "max"))):
            raise ValueError("Incompatible search trainer, space or objective")
        if cfg.dataset == "a_quarter" and (plan.epochs, plan.validation_epochs) != (1, 4):
            raise ValueError("Calibrated search requires one screening epoch and four validation epochs")
        pools = {cfg.dataset: (*plan.seeds, *plan.validation_seeds)}
        if self.pool_for("validation") != cfg.dataset:
            pools = {cfg.dataset: plan.seeds, self.pool_for("validation"): plan.validation_seeds}
        seeds = {}
        validation_ids = None
        for pool, pool_seeds in pools.items():
            pool_config = replace(cfg, dataset=pool)
            data = build_loaders(pool_config, self.adapters(pool_config))
            if data.split["official_test_used"] or data.metadata.inputs != configured_input(cfg):
                raise ValueError("Incompatible search input or partition")
            current_ids = data.split["sample_ids"]["validation"]
            if validation_ids is not None and validation_ids != current_ids:
                raise ValueError("Search and validation pools disagree on evaluation samples")
            validation_ids = current_ids
            dataset = dataset_record(data.source)
            for seed in pool_seeds:
                split = split_record(dataset, {**data.split, "seed": seed}, cfg.validation_fraction)
                key = f"{pool}/{seed}" if seed in plan.seeds and seed in plan.validation_seeds else str(seed)
                seeds[key] = dict(dataset=dataset.digest, split=split.digest,
                                        indices=data.split["split_sha256"])
        adapter = self.adapters(cfg)[cfg.dataset]
        adapter_path = component(PROJECT_ROOT, type(adapter))["module_path"]
        source = source_record(PROJECT_ROOT, (adapter_path,)).payload()
        training = cfg.as_dict()
        for key in ("data_dir", "output_dir", "seed", "epochs", "model_family", "channels", "hidden_features"):
            del training[key]
        execution = {key: training.pop(key) for key in ("hardware_profile", "publication_policy",
            "minimum_free_disk_mb", "setup_allocation_limit_bytes", "device", "download")}
        return dict(seeds=seeds, execution=execution, objective=dict(version=1, kind="committed-final-epoch",
            metric=cfg.task + "." + self.metric, data_seed=self.data_seed, training=training,
            source={k: source[k] for k in ("commit", "effective")},
            python=platform.python_version(), libraries={p: version(p) for p in
                ("torch", "torchvision", "numpy", "Pillow")}))

    def config_for(self, request):
        root = Path(request["root"]).absolute()
        model, seed = request["candidate"], request["seed"]
        return canonical_model_config(replace(self.config, model_family=model["family"],
            **model["parameters"], seed=seed, epochs=request["epochs"],
            dataset=self.pool_for(request.get("phase", "search")),
            output_dir=str(root / request["evaluation"])))

    def readback_contract(self, space, plan, frozen):
        context = self.contract(space, plan)
        # A terminal audit verifies each checkpoint's registered producer source. The
        # reader may have been updated since publication. Active runs still bind HEAD.
        context["objective"]["source"] = frozen["objective"]["source"]
        return context

    def evaluate(self, request, *, backend=None):
        if self.device != "cpu" and backend is None:
            raise ValueError("CUDA evaluation requires supervised trainer execution")
        root = Path(request["root"]).absolute()
        cfg = self.config_for(request)
        kwargs = {"backend": backend} if backend is not None else {}
        result = run_experiment(cfg, adapters=self.adapters(cfg), memory_root=root, **kwargs)
        if result["status"] != "completed" or result["official_test_used"]:
            raise ValueError("Incomplete search trial or unexpected partition")
        probe = result["checkpoint_validation"]["latest"]
        memory = result["memory"]
        if not probe["passed"]:
            raise ValueError("Final prediction check failed")
        return self.readback(request, memory["run"], memory["attempt"], memory["generation"], probe["checkpoint"])

    def verify(self, request, outcome):
        ref = outcome["evidence"]
        score, evidence = self.readback(request, ref["run"], ref["attempt"], ref["fence"], ref["checkpoint"])
        if evidence != ref or score != outcome["score"]:
            raise ValueError("Search outcome differs from authoritative readback")

    def readback(self, request, run, attempt, fence, publication):
        root = Path(request["root"]).absolute()
        cfg = self.config_for(request)
        context = request["context"]
        data = context["seeds"].get(str(cfg.seed)) or context["seeds"][f"{cfg.dataset}/{cfg.seed}"]
        database = root / "memory.sqlite3"
        if not database.is_file():
            raise ValueError("Missing authoritative trainer store")
        if any(os.path.lexists(str(database) + suffix) for suffix in (".recovery-hold", ".database-hold")):
            raise ValueError("HOLD: authoritative trainer store requires review")
        checkpoints = Checkpoints(SQLiteExperimentStore(database), cfg.publication_policy)
        # resolve verifies the original artifact and its full original configuration hash.
        latest = checkpoints.resolve(run, "latest", expected_split_sha256=data["indices"])
        if set(latest["config"]) != set(cfg.as_dict()):
            raise ValueError("Checkpoint configuration fields differ")
        original = ExperimentConfig.from_dict(latest["config"])
        if canonical(canonical_model_config(original).as_dict()) != canonical(cfg.as_dict()):
            raise ValueError("Checkpoint configuration mismatch")
        if latest["publication"]["id"] != publication:
            raise ValueError("Authoritative final checkpoint changed")
        row = checkpoints.records.record(publication)
        intent = json.loads(row["intent"])
        identity = intent["identity"]
        specification = checkpoints.records.contracts(row)["experiment"]
        if (not intent["final"] or intent["epoch"] != cfg.epochs or identity["run"] != run
                or identity["dataset"] != data["dataset"] or identity["split"] != data["split"]
                or identity["attempt"] != attempt or identity["fence"] != fence
                or specification["source"] != context["objective"]["source"]):
            raise ValueError("Committed checkpoint differs from search contract")
        score, = (m["value"] for m in intent["metrics"] if m["partition"] == "validation"
                  and m["metric"] == context["objective"]["metric"] and m["version"] == 1)
        evidence = dict(checkpoint=publication, **identity)
        if cfg.task == "classification_accuracy":
            evidence["loss"], = (m["value"] for m in intent["metrics"] if m["partition"] == "validation"
                                 and m["metric"] == cfg.task + ".loss" and m["version"] == 1)
        return score, evidence


class KaggleTrainerObjective(TrainerObjective):
    device = "cuda"
    requires_verified_scores = True

    def contract(self, space, plan):
        from . import native_runtime as runtime
        if (not runtime.kaggle_search() or self.config.dataset != "a_quarter"
                or self.config.cpu_threads > runtime.contract()["cpu_threads"]):
            raise ValueError("CUDA search requires the calibrated pools and a qualified Kaggle runtime")
        context = super().contract(space, plan)
        context["execution"]["destination"] = runtime.contract()
        return context

    def supervise(self, request, deadline):
        from .search_cuda import dispatch
        return dispatch(self.config.as_dict(), self.data_seed, self.metric, request, deadline)

    def verify(self, request, outcome):
        from .search_cuda import closed_outcome
        if closed_outcome(request) != outcome:
            raise ValueError("CUDA outcome differs from the supervised closeout")
        super().verify(request, outcome)
