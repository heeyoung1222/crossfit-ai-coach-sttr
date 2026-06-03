from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the CrossFit ST-TR project pipeline from one Python file."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Dataset root containing Training and Validation directories.",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "sttr")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--verify-samples", type=int, default=10)
    parser.add_argument("--smoke", action="store_true", help="Run a short GPU/CPU smoke test.")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-dataloader", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def resolve_data_root(args: argparse.Namespace) -> Path:
    if args.data_root is not None:
        return args.data_root
    env_root = os.environ.get("CROSSFIT_DATA_ROOT")
    if env_root:
        return Path(env_root)
    server_default = Path.home() / "jung_hy" / "data" / "02_labeling_data"
    if server_default.exists():
        return server_default
    local_default = Path(r"D:\크로스핏_동작_데이터\02_라벨링데이터")
    return local_default


def run_step(name: str, command: list[str], env: dict[str, str]) -> None:
    print(f"\n===== {name} =====", flush=True)
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def main() -> None:
    args = parse_args()
    data_root = resolve_data_root(args)
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    env = os.environ.copy()
    env["CROSSFIT_DATA_ROOT"] = str(data_root)

    print(f"project_root={PROJECT_ROOT}")
    print(f"data_root={data_root}")
    print(f"output_dir={output_dir}")
    print(f"python={sys.executable}")

    if not args.skip_verify:
        run_step(
            "1. CSV-JSON data verification",
            [
                sys.executable,
                "verify_sample_csv_json_pairs.py",
                "--data-root",
                str(data_root),
                "--num-samples",
                str(args.verify_samples),
            ],
            env,
        )

    if not args.skip_preprocess:
        run_step(
            "2. Build preprocessing artifacts",
            [sys.executable, "build_preprocessing_artifacts.py", "--data-root", str(data_root)],
            env,
        )

    if not args.skip_dataloader:
        run_step(
            "3. Check PyTorch DataLoader",
            [sys.executable, "check_dataloader.py"],
            env,
        )

    if not args.skip_train:
        if args.smoke:
            train_command = [sys.executable, "train_sttr.py", "--smoke", "--num-workers", "0"]
        else:
            train_command = [
                sys.executable,
                "train_sttr.py",
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--lr",
                str(args.lr),
                "--hidden-dim",
                str(args.hidden_dim),
                "--layers",
                str(args.layers),
                "--heads",
                str(args.heads),
                "--num-workers",
                str(args.num_workers),
                "--output-dir",
                str(output_dir),
            ]
        run_step("4. Train ST-TR model", train_command, env)

    if not args.skip_eval:
        checkpoint = PROJECT_ROOT / "runs" / "sttr_smoke" / "best_model.pt" if args.smoke else output_dir / "best_model.pt"
        eval_json = PROJECT_ROOT / "runs" / "sttr_smoke" / "eval_smoke.json" if args.smoke else output_dir / "eval.json"
        run_step(
            "5. Evaluate checkpoint",
            [
                sys.executable,
                "evaluate_model.py",
                "--checkpoint",
                str(checkpoint),
                "--output-json",
                str(eval_json),
            ],
            env,
        )

    print("\nPipeline finished.")
    print(f"Results: {output_dir if not args.smoke else PROJECT_ROOT / 'runs' / 'sttr_smoke'}")


if __name__ == "__main__":
    main()
