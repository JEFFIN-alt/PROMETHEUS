"""Restore in-memory CPU state. The caller owns admission and successor fencing."""
import random

import numpy as np
import torch

from ..memory.canonical import canonical


def restore_cpu_latest(checkpoints, run, resume_id, config, model, optimizer, data):
    """Use only in a private worker under the run lock, before creating an iterator."""
    progress = checkpoints.records.progress(run)
    if not progress["latest"]:
        raise ValueError("Recovery requires a committed epoch")
    latest = checkpoints.open(progress["latest"])
    doc = latest["publication"]
    if (doc["identity"]["run"] != run or doc["identity"]["resume"] != resume_id
            or doc["final"] or doc["epoch"] != progress["revision"]
            or doc["epoch"] != progress["epoch"] or doc["step"] != progress["step"]
            or doc["best"] != progress["best"] or doc["best_value"] != progress["best_value"]
            or canonical(doc["selection"]) != progress["selection"]):
        raise ValueError("Inconsistent or terminal checkpoint progress")
    if progress["best"] != progress["latest"]:
        best = checkpoints.open(progress["best"])["publication"]
        if (best["identity"]["run"] != run or best["identity"]["resume"] != resume_id
                or best["epoch"] > doc["epoch"]):
            raise ValueError("Invalid retained best checkpoint")
    rng = latest["random_state"]
    disabled = {"status": "disabled"}
    if (any(component != disabled for component in (rng["cuda"], rng["workers"],
            rng["custom_transform"], latest["scheduler"], latest["amp_scaler"]))
            or data.training.num_workers or data.validation.num_workers
            or latest["split_sha256"] != data.split["split_sha256"]
            or type(optimizer) is not torch.optim.AdamW):
        raise ValueError("Unsupported CPU restoration profile")
    # Successor output directories may differ. Scientific compatibility is bound
    # by the independently reconstructed resume ID, including the dataset/split.
    if config.cpu_threads != torch.get_num_threads() or not torch.are_deterministic_algorithms_enabled():
        raise ValueError("CPU determinism settings differ")
    layout = model.state_dict()
    if (layout.keys() != latest["model"].keys() or any(
            v.device.type != "cpu" or v.shape != latest["model"][k].shape
            or v.dtype != latest["model"][k].dtype or v.layout != latest["model"][k].layout
            for k, v in layout.items())):
        raise ValueError("CPU model layout mismatch")
    names = {id(t): name for name, t in model.named_parameters()}
    groups = [[names.get(id(t)) for t in group["params"]] for group in optimizer.param_groups]
    if groups != latest["optimizer_spec"]["groups"]:
        raise ValueError("CPU optimizer parameter ordering mismatch")
    model.load_state_dict(latest["model"], strict=True)
    optimizer.load_state_dict(latest["optimizer"])
    state = rng["numpy"]
    np.random.set_state((state["algorithm"], np.asarray(state["keys"], dtype=np.uint32),
                         state["position"], state["has_gauss"], state["cached_gaussian"]))
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch_cpu"])
    data.training.generator.set_state(rng["training_loader"])
    data.validation.generator.set_state(rng["validation_loader"])
    return progress
