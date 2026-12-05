"""R2-A finite conditional image architecture space and replayable strategies."""
from dataclasses import dataclass
import random
from typing import Protocol

from .memory.canonical import Record


def positive(value):
    return type(value) is int and value > 0


@dataclass(frozen=True)
class Space:
    shape: tuple
    classes: int
    families: tuple
    widths: tuple
    hidden: tuple
    max_parameters: int
    version: int = 1

    def candidates(self):
        from .engine.model import resolve_model
        if (type(self.version) is not int or self.version != 1 or len(self.shape) != 3
                or not all(map(positive, self.shape)) or not positive(self.classes)
                or self.classes < 2 or not positive(self.max_parameters)):
            raise ValueError("Invalid search space contract")
        if not self.families or set(self.families) - {"linear", "small_cnn"}:
            raise ValueError("Unsupported search family")
        inputs, height, width = self.shape
        candidates = {}

        def add(family, params, count):
            if count <= self.max_parameters:
                model = dict(family=family, version=resolve_model(family).version, parameters=params)
                key = Record.make("search-candidate", dict(model=model, shape=self.shape,
                                                          classes=self.classes)).digest
                candidates[key] = model

        if "linear" in self.families:
            add("linear", {}, (inputs * height * width + 1) * self.classes)
        if "small_cnn" in self.families:
            if (len(self.widths) * len(self.hidden) > 4096
                    or not all(map(positive, self.hidden))):
                raise ValueError("Invalid or oversized CNN panel")
            for channels in self.widths:
                if not channels or not all(map(positive, channels)):
                    raise ValueError("Invalid CNN stages")
                if len(channels) >= min(height, width).bit_length():
                    continue
                incoming, conv = inputs, 0
                for outgoing in channels:
                    conv += (9 * incoming + 1) * outgoing
                    incoming = outgoing
                pooled = incoming * min(4, height >> len(channels)) * min(4, width >> len(channels))
                for hidden in self.hidden:
                    add("small_cnn", dict(channels=list(channels), hidden_features=hidden),
                        conv + (pooled + 1) * hidden + (hidden + 1) * self.classes)
        return candidates


class Strategy(Protocol):
    """Construction/specification are pure. External mutations must use the durable token."""
    def specification(self) -> dict: ...
    def ask_for(self, token: str) -> str | None: ...
    def tell_for(self, token: str, candidate: str, outcomes: list) -> None: ...
    def restore_for(self, token: str, candidate: str, outcomes: list) -> None: ...


class SeededRandom:
    """Shuffle a canonical set once. History replay consumes its exact prefix."""
    def __init__(self, candidates, seed):
        self.order = sorted(candidates)
        random.Random(seed).shuffle(self.order)
        self.position = 0

    def specification(self):
        return dict(id="uniform-shuffle", version=1, order=tuple(self.order))

    def ask(self):
        return self.order[self.position] if self.position < len(self.order) else None

    def ask_for(self, token):
        return self.ask()

    def tell_for(self, token, candidate, outcomes):
        # Random has only local replay state. Persistent adapters must deduplicate by token.
        self.tell(candidate, outcomes)

    def restore_for(self, token, candidate, outcomes):
        # Replay only this process's cursor. Never issue a second external tell.
        SeededRandom.tell(self, candidate, outcomes)

    def tell(self, candidate, outcomes):
        if self.position >= len(self.order) or candidate != self.order[self.position] or not outcomes:
            raise ValueError("HOLD: history differs from seeded proposal order")
        self.position += 1
