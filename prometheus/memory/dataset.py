"""Hash stable pre-transform samples, independently of sampler order or path."""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from .canonical import Record, canonical, prefix


def _rows(source):
    if source.raw_tensors is None:
        raise ValueError("Dataset adapter must declare stable source images and labels for MEMORY")
    images, labels = source.raw_tensors
    if len(images) != len(source.sample_ids) or len(labels) != len(images):
        raise ValueError("Raw sample count differs from adapter membership")
    for index, (sample_id, role) in enumerate(zip(source.sample_ids, source.partition_roles, strict=True)):
        image = images[index].detach().cpu().numpy()
        # A single contiguous little-endian sample is the largest tensor copy.
        image = np.ascontiguousarray(image, dtype=image.dtype.newbyteorder("<"))
        label = labels[index].item()
        if type(label) is not int or not 0 <= label < source.metadata.targets.num_classes:
            raise ValueError("Invalid raw classification target")
        yield canonical({"id": sample_id, "role": role, "target": label,
                         "dtype": image.dtype.str, "shape": image.shape,
                         "sha256": hashlib.sha256(image.tobytes(order="C")).hexdigest()}) + b"\n"


def dataset_record(source, directory=None):
    """Publish a content-addressed manifest or just remeasure it on the same snapshot."""
    digest = hashlib.sha256(prefix("sample-manifest"))
    size = 0
    temporary = None
    try:
        if directory is not None:
            directory = Path(directory)
            directory.mkdir(exist_ok=True)
            if directory.resolve() != directory.absolute():
                raise ValueError("Manifest directory must be canonical")
            temporary = tempfile.NamedTemporaryFile(dir=directory, prefix=".samples-", delete=False)
        for row in _rows(source):
            digest.update(row)
            size += len(row)
            if temporary is not None:
                temporary.write(row)
        hexdigest = digest.hexdigest()
        if temporary is not None:
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            target = directory / (hexdigest + ".jsonl")
            try:
                os.link(temporary.name, target)
            except FileExistsError:
                if target.is_symlink() or not target.is_file():
                    raise ValueError("Invalid existing sample manifest")
                existing = hashlib.sha256(prefix("sample-manifest"))
                with target.open("rb") as handle:
                    for block in iter(lambda: handle.read(65536), b""):
                        existing.update(block)
                if existing.hexdigest() != hexdigest:
                    raise ValueError("Existing sample manifest content conflicts")
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        return Record.make("dataset", {"metadata": source.metadata.as_dict(),
                           "sample_manifest": hexdigest, "sample_manifest_bytes": size,
                           "sample_encoding": "ordered_canonical_jsonl_v1"})
    finally:
        if temporary is not None:
            temporary.close()
            Path(temporary.name).unlink(missing_ok=True)


def split_record(dataset, split, fraction):
    return Record.make("split", {"dataset": dataset.digest, "strategy": split["strategy"],
                       "seed": split["seed"], "validation_fraction": float(fraction),
                       "declared": split["declared_partition_sample_ids"],
                       "members": split["sample_ids"], "official_test_used": split["official_test_used"]})
