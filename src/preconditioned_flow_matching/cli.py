"""Command-line tools for preparing data, training, and generating samples."""

import argparse
import logging
from importlib import import_module
from pathlib import Path

import yaml

from .config import count, load_config
from .flow_matching import EVALUATIONS_PER_STEP
from .runtime import Runtime

SYNTHETIC = {"gaussian", "gaussian_mixture"}


def _positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="preconditioned-flow-matching",
        description="Prepare data, train models, and sample with Preconditioned Flow Matching.",
    )
    parser.add_argument(
        "--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS
    )
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config", type=Path, required=True, help="Experiment YAML recipe"
    )
    common.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a recipe value",
    )
    common.add_argument(
        "--data-dir", type=Path, help="Directory for datasets and caches"
    )
    common.add_argument("--output-dir", type=Path, help="Directory for generated files")
    common.add_argument("--device", help="auto, cpu, cuda, or cuda:INDEX")
    common.add_argument("--seed", type=int, help="Random seed")

    prepare = commands.add_parser(
        "prepare",
        parents=[common],
        help="Prepare a dataset or generate a synthetic target",
    )
    prepare.add_argument(
        "--num-samples", type=_positive, help="Number of synthetic target points"
    )
    prepare.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        help="Save a synthetic target plot",
    )

    checkpoints = argparse.ArgumentParser(add_help=False)
    checkpoints.add_argument(
        "--preconditioner-checkpoint",
        type=Path,
        help="An existing preconditioner checkpoint",
    )
    checkpoints.add_argument(
        "--vae-checkpoint", type=Path, help="A trained MNIST VAE checkpoint"
    )

    train = commands.add_parser(
        "train", parents=[common, checkpoints], help="Train all stages or select one"
    )
    train.add_argument(
        "--stage", choices=["all", "vae", "preconditioner", "flow"], default="all"
    )
    train.add_argument(
        "--resume", type=Path, help="Resume a single stage from a training checkpoint"
    )

    sample = commands.add_parser(
        "sample",
        parents=[common, checkpoints],
        help="Generate samples from trained models",
    )
    sample.add_argument(
        "--checkpoint", type=Path, required=True, help="Trained main flow checkpoint"
    )
    sample.add_argument("--num-samples", type=_positive)
    sample.add_argument("--batch-size", type=_positive, help="Sampling batch size")
    sample.add_argument("--solver", choices=sorted(EVALUATIONS_PER_STEP))
    budget = sample.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=_positive, help="Main-flow integration steps")
    budget.add_argument(
        "--nfe", type=_positive, help="Main-flow vector-field evaluations"
    )
    sample.add_argument(
        "--preconditioner-steps", type=_positive, help="Inverse-flow integration steps"
    )
    sample.add_argument(
        "--label", choices=range(10), type=int, help="Generate a specific MNIST digit"
    )
    sample.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        help="Save a synthetic sample plot",
    )
    return parser


def _apply_flags(config: dict, args: argparse.Namespace) -> None:
    for name in ("data_dir", "output_dir", "device"):
        value = getattr(args, name)
        if value is not None:
            config[name] = str(value)
    if args.command == "sample" and args.output_dir is None:
        config["output_dir"] = str(Path(config["output_dir"]) / "samples")

    sampling = config["sampling"]
    if args.seed is not None:
        config["seed"] = count({"seed": args.seed}, "seed", minimum=0)
    elif args.command == "sample":
        config["seed"] = count(sampling, "seed", minimum=0)

    experiment = config["experiment"]
    preconditioner_type = config["preconditioner"].get("type")
    if args.command in {"prepare", "sample"}:
        args.num_samples = args.num_samples or count(sampling, "num_samples")
        if experiment not in SYNTHETIC and args.plot is not None:
            raise ValueError("--plot is available for synthetic experiments")
        if args.plot is None:
            args.plot = sampling.get("plot", False)
    if args.command == "prepare":
        return
    if args.vae_checkpoint is not None and experiment != "mnist":
        raise ValueError("--vae-checkpoint is only used for MNIST")
    if args.command == "train":
        if args.stage == "all" and args.resume is not None:
            raise ValueError("Use --stage with --resume to select the stage to restore")
        if args.stage == "vae" and (
            args.vae_checkpoint or args.preconditioner_checkpoint
        ):
            raise ValueError("The VAE stage takes an optional --resume checkpoint")
        return

    if args.label is not None and experiment != "mnist":
        raise ValueError("--label is only used for MNIST")
    if args.preconditioner_steps is not None and preconditioner_type != "flow_matching":
        raise ValueError(
            "--preconditioner-steps requires a Flow Matching preconditioner"
        )
    args.batch_size = args.batch_size or count(sampling, "batch_size")
    args.solver = args.solver or sampling.get("solver")
    if not isinstance(args.solver, str) or args.solver not in EVALUATIONS_PER_STEP:
        raise ValueError(f"Unknown sampling solver {args.solver!r}")
    if experiment not in SYNTHETIC | {"mnist"} and args.solver == "sine_cosine_rk4":
        raise ValueError(
            "The sine/cosine RK4 sampler is only available in the forward direction"
        )
    if args.nfe is not None:
        steps, remainder = divmod(args.nfe, EVALUATIONS_PER_STEP[args.solver])
        if remainder or steps == 0:
            raise ValueError(
                f"--nfe must be a positive multiple of {EVALUATIONS_PER_STEP[args.solver]} for {args.solver}"
            )
        args.steps = steps
    else:
        args.steps = args.steps or count(sampling, "steps")
    if args.solver == "endpoint_euler" and args.steps < 2:
        raise ValueError("The inclusive Euler grid requires at least two steps")


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_config(args.config, args.set)
        _apply_flags(config, args)
        experiment = config["experiment"]
        if experiment in SYNTHETIC:
            implementation = "synthetic"
        elif experiment == "mnist":
            implementation = "mnist"
        else:
            implementation = "latent_images"
        module = import_module(f".{implementation}", __package__)
        distributed = args.command == "train" and experiment == "mnist"
        with Runtime(config, distributed=distributed) as runtime:
            if runtime.primary:
                logging.info("%s on %s", config["name"], runtime.device)
            getattr(module, args.command)(config, runtime, args)
    except (ValueError, KeyError, OSError, ImportError, yaml.YAMLError) as error:
        if isinstance(error, KeyError):
            parser.error(f"Missing configuration setting {error}")
        parser.error(str(error))
