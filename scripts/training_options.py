"""Shared training flags. Keep --dry-run independent of torch and peft."""

import argparse


def add_speed_options(parser):
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True,
                        help="Write TensorBoard events under each run's tensorboard/ directory, except in benchmarks.")
    parser.add_argument("--lora", action="store_true", help="Train only PEFT adapters.")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16, help="Adapter scaling, independent of H3 penalties.")
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lora-last-layers", type=int, metavar="N",
                        help="Adapt only the last N Qwen2 blocks. Default: all blocks.")
    parser.add_argument("--lora-targets", nargs="+", default=["q_proj", "v_proj"],
                        help="Projection names or all-linear.")
    parser.add_argument("--compile", action="store_true", help="torch.compile on the training forward only.")
    parser.add_argument("--compile-backend", choices=("inductor", "aot_eager", "eager"), default="inductor")
    parser.add_argument("--fast-sampler", action=argparse.BooleanOptionalAction, default=False,
                        help="Batch train-trie decisions across microbatches on Qwen2.")
    parser.add_argument("--bucket-window", type=int, default=0, metavar="ROWS",
                        help="Group similar histories in shuffled windows. Zero disables bucketing.")
    parser.add_argument("--device-trie", action="store_true",
                        help="Use tensor-based train-trie sampling with a static KV cache on Qwen2.")
    parser.add_argument("--cuda-graphs", action="store_true",
                        help="Capture one token of Qwen2 decoding. Enables --device-trie.")
    parser.add_argument("--share-prompt", action=argparse.BooleanOptionalAction, default=False,
                        help="Reuse prompt hidden states between SFT and Flow on Qwen2 SDPA.")
    parser.add_argument("--benchmark-steps", type=int,
                        help="Time this many updates after warmup. Skip validation and checkpoints.")
    parser.add_argument("--benchmark-warmup", type=int, default=3, help="Untimed updates before benchmarking.")


def check_speed_options(parser, args):
    if args.lora_last_layers is not None and (not args.lora or args.lora_last_layers < 1):
        parser.error("--lora-last-layers requires LoRA and a positive layer count")
    if args.cuda_graphs:
        args.device_trie = True
        if args.device not in ("auto", "cuda") and not args.device.startswith("cuda:"):
            parser.error("--cuda-graphs requires a CUDA device")
    if (args.device_trie or args.bucket_window) and not args.fast_sampler:
        parser.error("--device-trie, --cuda-graphs and bucketing require --fast-sampler or --fast")
    if args.bucket_window and args.bucket_window < args.batch_size * args.gradient_accumulation_steps:
        parser.error("--bucket-window must fit an entire effective batch or be 0")
    if min(args.lora_rank, args.lora_alpha) < 1 or not 0 <= args.lora_dropout < 1:
        parser.error("Use positive LoRA rank/alpha and dropout in [0, 1)")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.benchmark_steps is not None:
        args.tensorboard = False
        if args.benchmark_steps < 1 or args.benchmark_warmup < 0:
            parser.error("Use positive --benchmark-steps and nonnegative --benchmark-warmup")
        if args.max_steps is not None or getattr(args, "eval_only", False):
            parser.error("--benchmark-steps is incompatible with --max-steps and --eval-only")
