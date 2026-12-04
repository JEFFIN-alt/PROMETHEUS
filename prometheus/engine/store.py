"""Storage boundary for the current local run artifacts."""
from pathlib import Path
from typing import Protocol
from .checkpoint import atomic_json, load_checkpoint, save_checkpoint


class ExperimentStore(Protocol):
    def write_record(self, name, value) -> None: ...
    def save_checkpoint(self, name, payload) -> None: ...
    def load_checkpoint(self, name, config, split_digest): ...
    def checkpoint_size(self, name) -> int: ...


class LocalArtifactStore:
    def __init__(self, output):
        self.output = Path(output).absolute()
        if self.output.resolve() != self.output or not self.output.is_dir():
            raise ValueError("Artifact root must be an existing canonical directory")

    def _path(self, name, suffix):
        if (not isinstance(name, str) or name in ("", ".", "..")
                or any(c in name for c in ("/", chr(92), ":", chr(0)))):
            raise ValueError("Artifact name must be a single relative filename")
        if self.output.resolve() != self.output or not self.output.is_dir():
            raise ValueError("Artifact root no longer resolves to the authorized directory")
        path = self.output / (name + suffix)
        if path.is_symlink() or path.resolve().parent != self.output:
            raise ValueError("Artifact path must stay inside the root without symlinks")
        return path

    def write_record(self, name, value):
        atomic_json(self._path(name, ".json"), value)

    def save_checkpoint(self, name, payload):
        save_checkpoint(self._path(name, ".pt"), payload)

    def load_checkpoint(self, name, config, split_digest):
        return load_checkpoint(self._path(name, ".pt"), config, split_digest)

    def checkpoint_size(self, name):
        return (self._path(name, ".pt")).stat().st_size
