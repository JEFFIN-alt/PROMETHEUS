"""CPU search objective backed by the normal fenced trainer and committed metrics."""
from dataclasses import dataclass, replace
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

from .config import ExperimentConfig, PROJECT_ROOT
from .engine.data import DATASET_ADAPTERS, build_loaders, configured_input, split_indices
from .engine.publication import Checkpoints
from .engine.trainer import run_experiment
from .memory.dataset import dataset_record, split_record
from .memory.canonical import canonical
from .memory.repository import SQLiteExperimentStore
from .memory.source import source_record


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

    def contract(self, space, plan):
        cfg = self.config
        if (cfg.device != "cpu" or cfg.num_workers != 0 or cfg.download
                or tuple(space.shape) != configured_input(cfg).shape or space.classes != cfg.num_classes
                or (self.metric, plan.direction) not in (("loss", "min"), ("accuracy", "max"))):
            raise ValueError("Incompatible CPU trainer, search space or objective")
        data = build_loaders(cfg, {cfg.dataset: FixedPool(self.data_seed)})
        if data.split["official_test_used"] or data.metadata.inputs != configured_input(cfg):
            raise ValueError("Incompatible search input or partition")
        dataset = dataset_record(data.source)
        seeds = {}
        for seed in (*plan.seeds, *plan.validation_seeds):
            split = split_record(dataset, {**data.split, "seed": seed}, cfg.validation_fraction)
            seeds[str(seed)] = dict(dataset=dataset.digest, split=split.digest,
                                    indices=data.split["split_sha256"])
        source = source_record(PROJECT_ROOT).payload()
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
            output_dir=str(root / request["evaluation"])))

    def readback_contract(self, space, plan, frozen):
        context = self.contract(space, plan)
        # A terminal audit verifies each checkpoint's registered producer source. The
        # reader may have been updated since publication. Active runs still bind HEAD.
        context["objective"]["source"] = frozen["objective"]["source"]
        return context

    def evaluate(self, request):
        root = Path(request["root"]).absolute()
        cfg = self.config_for(request)
        result = run_experiment(cfg, adapters={cfg.dataset: FixedPool(self.data_seed)}, memory_root=root)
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
        data = context["seeds"][str(cfg.seed)]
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
        return score, dict(checkpoint=publication, **identity)
