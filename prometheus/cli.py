import argparse
from dataclasses import replace
import json
import logging
from .config import ExperimentConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description="PROMETHEUS foundational image classification engine")
    parser.add_argument("--config", help="JSON configuration path")
    parser.add_argument("--dataset", help="Registered dataset ID")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:<index>")
    parser.add_argument("--model-family")
    parser.add_argument("--task")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--pause-after-epoch", type=int, help="Pause after this nonfinal epoch commits")
    parser.add_argument("--resume-run", help="Continue an explicitly paused CPU run in a new output directory")
    parser.add_argument("--output-dir", help="New directory inside the project")
    parser.add_argument("--memory-root", help="Shared local store directory under experiments")
    parser.add_argument("--repetition", help="Explicit scientific repetition ID")
    parser.add_argument("--repetition-reason", help="Scientific reason for this repetition")
    parser.add_argument("--download", action="store_true",
                        help="Explicitly permit Fashion-MNIST download; requires user approval")
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = ExperimentConfig.from_json(arguments.config) if arguments.config else ExperimentConfig()
        overrides = {name: getattr(arguments, name) for name in ("dataset", "device", "epochs", "output_dir", "model_family", "task")
                     if getattr(arguments, name) is not None}
        if arguments.download:
            overrides["download"] = True
        config = replace(config, **overrides)
        from .engine.trainer import run_experiment
        result = run_experiment(config, memory_root=arguments.memory_root, repetition=arguments.repetition,
                                repetition_reason=arguments.repetition_reason,
                                pause_after_epoch=arguments.pause_after_epoch, resume_run=arguments.resume_run)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        logging.getLogger("prometheus").warning("Interrupted by user")
        return 130
    except (ValueError, RuntimeError, OSError) as error:
        logging.getLogger("prometheus").error("%s", error)
        return 1
