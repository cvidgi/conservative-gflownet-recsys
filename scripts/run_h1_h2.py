import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/amazon2018/Video_Games")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/h1_h2")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8], default=8,
                        help="Reduce if VRAM is tight. The effective training batch stays at 32.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without reading data or loading Qwen.")
    args = parser.parse_args(argv)
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative training seeds")
    return args


def prepare_data(data):
    from datasets import build_examples, preprocess_amazon2018

    if not data.exists():
        raw = ROOT / "data/raw/amazon2018"
        if not (raw / "Video_Games.json.gz").is_file() or not (raw / "meta_Video_Games.json.gz").is_file():
            sys.exit("Missing Video Games archives. Run bash scripts/download_amazon2018.sh first.")
        if data.name != "Video_Games":
            sys.exit(f"Missing prepared category directory: {data}")
        preprocess_amazon2018("Video_Games", raw, data.parent)
    if not (data / "examples").exists():
        build_examples(data)
    files = [data / "catalog.csv.gz", *(data / f"examples/{s}.jsonl.gz" for s in ("train", "validation", "test"))]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def stages(args, seed):
    common = ["--data-dir", args.data_dir.resolve(), "--device", "cuda", "--max-length", 416,
              "--batch-size", args.batch_size, "--num-beams", 10]
    for variant in ("flower", "cflower"):
        out = args.output_dir / f"seed_{seed}" / variant
        train = ["train_recommender.py", *common, "--model-name", MODEL, "--variant", variant,
                 "--output-dir", out, "--seed", seed, "--epochs", 1, "--precision", "full-bf16",
                 "--gradient-accumulation-steps", 32 // args.batch_size, "--learning-rate", 1e-4,
                 "--lora", "--lora-last-layers", 8, "--share-prompt", "--fast-sampler", "--device-trie",
                 "--bucket-window", 512, "--save-best-only", "--no-tensorboard"]
        if not args.no_cuda_graphs:
            train.append("--cuda-graphs")
        if args.local_files_only:
            train.append("--local-files-only")
        yield train, out / "data_config.json"
        yield ["evaluate_h1_h2.py", *common, "--checkpoint", out / "best", "--local-files-only",
               "--precision", "bfloat16", "--reserve-item-tokens", "--split", "test",
               "--catalog-users", -1, "--catalog-chunk-size", 24, "--output-dir", out / "test"], out / "test/summary.json"


def run(args):
    started = monotonic()
    labels = ("Train Flower", "Evaluate Flower", "Train CFlower", "Evaluate CFlower", "Compare H1/H2")

    def launch(step, cmd, completed=None):
        prefix = f"[{step}/{len(labels)}] seed {seed} ({i}/{len(args.seeds)}) | {labels[step - 1]}"
        if not args.dry_run and completed is not None and completed.is_file():
            print(f"{prefix} | already complete", flush=True)
            return
        argv = [sys.executable, "-u", str(SCRIPTS / cmd[0]), *map(str, cmd[1:])]
        if args.dry_run:
            print(subprocess.list2cmdline(argv))
            return
        print(f"\n{prefix} | starting", flush=True)
        stage_start = monotonic()
        subprocess.run(argv, check=True)
        now = monotonic()
        print(f"{prefix} | done in {(now - stage_start) / 60:.1f} min | total {(now - started) / 60:.1f} min", flush=True)

    if not args.dry_run:
        print("Preparing Video Games...", flush=True)
        sys.path.insert(0, str(ROOT))
        hashes = prepare_data(args.data_dir)
        args.output_dir.mkdir(parents=True, exist_ok=True)

    for i, seed in enumerate(args.seeds, 1):
        plan = list(stages(args, seed))
        if not args.dry_run:
            manifest = args.output_dir / f"seed_{seed}" / "plan.json"
            config = {"data": hashes, "commands": [list(map(str, cmd)) for cmd, _ in plan]}
            if manifest.exists():
                if json.loads(manifest.read_text(encoding="utf-8")) != config:
                    sys.exit(f"Data or settings changed for seed {seed}. Choose a new --output-dir.")
            else:
                manifest.parent.mkdir()
                manifest.write_text(json.dumps(config, indent=2), encoding="utf-8")
        for step, (cmd, completed) in enumerate(plan, 1):
            launch(step, cmd, completed)
        paired = args.seeds[:i]
        dirs = [args.output_dir / f"seed_{s}" for s in paired]
        report = args.output_dir / "comparison.json"
        launch(len(labels), ["compare_h1_h2.py", "--subtb", *(d / "flower/test" for d in dirs),
                             "--csubtb", *(d / "cflower/test" for d in dirs), "--training-seeds", *paired,
                             "--output", report, "--report", report.with_suffix(".md")])
        if not args.dry_run:
            print(f"Results: {report}", flush=True)


if __name__ == "__main__":
    run(parse_args())
