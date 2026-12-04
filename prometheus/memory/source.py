"""Local Git evidence. Only explicitly scientific, non-secret source paths are read."""
import hashlib
import inspect
from pathlib import Path
import re
import subprocess

from .canonical import Record


POLICY = "local-python+selected-components+build-declarations+resolved-config/v1"
DECLARATIONS = {"pyproject.toml", "requirements.txt", "requirements.lock", "uv.lock", "poetry.lock"}
SENSITIVE = re.compile(r"(^|[._/-])(secret[s]?|credential[s]?|private|token[s]?|password[s]?|keys?)([._/-]|$)", re.I)


def _safe(path):
    return (not SENSITIVE.search(path) and not any(p.startswith(".") or p == "__pycache__"
                                                    for p in Path(path).parts))


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True,
                          timeout=15).stdout


def _index(root, args):
    result = {}
    for item in _git(root, *args).split(b"\0"):
        if item:
            meta, path = item.split(b"\t", 1)
            mode, middle, last = meta.decode().split()
            if args[0] == "ls-files" and last != "0":
                raise ValueError("Unmerged source index")
            result[path.decode()] = (mode, middle if args[0] == "ls-files" else last)
    return result


def component(root, obj):
    path = Path(inspect.getsourcefile(obj) or "").resolve()
    if not path.is_relative_to(root) or path.suffix != ".py":
        raise ValueError("Registered component requires an identifiable local source module")
    name = path.relative_to(root).as_posix()
    if not _safe(name) or name.split("/")[0] not in {"prometheus", "tests", "plugins"}:
        raise ValueError("Registered component lies outside approved source directories")
    return {"module_path": name, "qualified_name": obj.__qualname__}


def source_record(root, extra=()):
    root = Path(root).resolve()
    extra = set(extra)
    if any(not _safe(p) or p.split("/")[0] not in {"prometheus", "plugins", "tests"}
           or Path(p).suffix != ".py" or ".." in Path(p).parts for p in extra):
        raise ValueError("Unsafe component source path")

    def configuration(p):
        return p.startswith("configs/") and p.endswith(".json")

    def relevant(p):
        return _safe(p) and (configuration(p) or p in DECLARATIONS or p in extra or
                             (p.startswith(("prometheus/", "plugins/")) and p.endswith(".py")))

    # Restrict Git enumeration even when large data directories are untracked.
    scope = ["--", "prometheus", "plugins", "configs", *sorted(DECLARATIONS | extra)]
    probe = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "--quiet", "HEAD"],
                           capture_output=True, timeout=15)
    if probe.returncode not in (0, 1):
        raise ValueError("Cannot establish Git provenance")
    head = probe.stdout.decode().strip() or None
    base = _index(root, ["ls-tree", "-rz", head, *scope]) if head else {}
    tree = _git(root, "rev-parse", head + "^{tree}").decode().strip() if head else None
    index = _index(root, ["ls-files", "--stage", "-z", *scope])
    def others(*options):
        return {x.decode() for x in _git(root, "ls-files", "--others", *options,
                "--exclude-standard", "-z", *scope).split(b"\0") if x}
    ignored = others("--ignored")
    if any(relevant(p) for p in ignored):
        raise ValueError("Ignored relevant source requires an explicit provenance policy")
    object_format = _git(root, "rev-parse", "--show-object-format").decode().strip()
    files, changes = {}, {}
    for name in sorted(filter(relevant, set(index) | set(base) | others())):
        path = root / name
        if path.resolve() != path or path.is_symlink():
            raise ValueError("Symlink in effective source")
        actual = None
        if path.exists():
            if not path.is_file():
                raise ValueError("Unsupported effective source entry")
            with path.open("rb") as handle:
                scientific = hashlib.sha256()
                blob = hashlib.new(object_format, f"blob {path.stat().st_size}\0".encode())
                for block in iter(lambda: handle.read(65536), b""):
                    scientific.update(block)
                    blob.update(block)
                checksum = scientific.hexdigest()
            mode = "100755" if path.stat().st_mode & 0o111 else "100644"
            files[name] = [mode, checksum]
            actual = (mode, blob.hexdigest())
        if actual != index.get(name) or index.get(name) != base.get(name):
            changes[name] = {"head": base.get(name), "index": index.get(name), "working": files.get(name)}
    # Config templates carry audit evidence. The resolved selected values enter the scientific spec.
    effective_files = {name: value for name, value in files.items() if not configuration(name)}
    effective = Record.make("effective-source", {"policy": POLICY, "files": effective_files})
    return Record.make("source", {"policy": POLICY, "commit": head, "head_tree": tree,
                                  "effective": effective.digest, "files": files, "changes": changes})
