#!/usr/bin/env python3
"""Colab G4 (96 GB) / A100-H100 (80 GB) Stage 2 BF16 LoRA KD+CE runner.

Expected files uploaded to `/content/work/` before running:
  - `/content/work/prune_lab_src.tar.gz` (packed src/ + pyproject.toml)
  - `/content/work/plan.json` (15 KB HOPE 25% pruning plan)
  - `/content/work/routers.safetensors` (15 MB Stage 1 calibrated routers)
  - `/content/work/recovery_llmjp41_20m.parquet` (~30-40 MB 20M-token dataset)
  - `/content/work/recover_lora_llmjp41_25pct.yaml`

Run on an existing Colab session via:
  colab --auth=adc exec -s <session> -f scripts/colab_stage2_lora.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path("/content/work")
REPO_DIR = WORK_DIR / "prune-lab"
CACHE_DIR = WORK_DIR / "teacher_cache_20m"
OUT_DIR = WORK_DIR / "stage2_out"
HF_CACHE = WORK_DIR / "hf_cache"
LOG_FILE = WORK_DIR / "stage2.log"
MODEL_ID = "llm-jp/llm-jp-4.1-32b-a3b-thinking"


def log_line(msg: str) -> None:
    print(msg, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as lf:
        lf.write(msg + "\n")


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    log_line(f"\n>>> {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    with open(LOG_FILE, "a", encoding="utf-8") as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pkill", "-9", "-f", "prune_lab.cli.main"], check=False)

    # 1. Hardware sanity check (require >= 75 GB VRAM for full BF16 Teacher + Student)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available on Colab runtime!")
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    print(f"[GPU] {props.name} | VRAM: {vram_gb:.1f} GiB | PyTorch: {torch.__version__}", flush=True)
    if vram_gb < 75.0:
        raise RuntimeError(
            f"Stage 2 full BF16 requires >= 80 GB VRAM (G4 96 GB / A100 80 GB / H100 80 GB), got {vram_gb:.1f} GiB."
        )

    total_d, _used_d, free_d = shutil.disk_usage("/content")
    with open("/proc/meminfo", encoding="utf-8") as mf:
        mem = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in mf)}
    log_line(
        f"[RAM] {mem['MemAvailable'] / (1024**2):.1f} GiB avail / {mem['MemTotal'] / (1024**2):.1f} GiB total | "
        f"[Disk /content] {free_d / (1024**3):.1f} GiB free / {total_d / (1024**3):.1f} GiB total"
    )

    # 2. Unpack & install prune-lab (skip deps already satisfied on Colab)
    tar_path = WORK_DIR / "prune_lab_src.tar.gz"
    if tar_path.exists():
        REPO_DIR.mkdir(parents=True, exist_ok=True)
        run_cmd(["tar", "-xzf", str(tar_path), "-C", str(REPO_DIR)])
        run_cmd(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-deps",
                "--ignore-requires-python",
                "-e",
                str(REPO_DIR),
            ]
        )
        # Ensure required packages (specifically transformers>=5.0 for fused 3D Qwen3MoeExperts)
        run_cmd(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "typer",
                "rich",
                "pydantic>=2.0",
                "safetensors",
                "pyarrow",
                "pyyaml",
                "transformers>=5.0.0",
                "huggingface_hub",
                "hf-transfer",
            ]
        )

    env = os.environ.copy()
    env["HF_HOME"] = str(HF_CACHE)
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    # 3. Read max_seq_len from uploaded YAML config so teacher cache & training stay aligned
    cfg_path = WORK_DIR / "recover_lora_llmjp41_25pct.yaml"
    import yaml

    with open(cfg_path, encoding="utf-8") as cf:
        raw_cfg = yaml.safe_load(cf) or {}
    max_seq_len = int(raw_cfg.get("max_seq_len") or 4096)
    cache_bs = 4 if max_seq_len >= 6144 else 8

    # Build 20M-token offline Top-64 teacher cache in direct mode (skip if already complete)
    data_path = WORK_DIR / "recovery_llmjp41_20m.parquet"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing recovery dataset: {data_path}")

    if not (CACHE_DIR / "meta.json").exists():
        run_cmd(
            [
                sys.executable,
                "-m",
                "prune_lab.cli.main",
                "recover-cache",
                "--orig",
                MODEL_ID,
                "--data",
                str(data_path),
                "--cache-dir",
                str(CACHE_DIR),
                "--mode",
                "direct",
                "--batch-size",
                str(cache_bs),
                "--max-seq-len",
                str(max_seq_len),
                "--top-k",
                "64",
                "--temperature",
                "1.0",
            ],
            env=env,
        )
    else:
        print(f"[Cache] Reusing existing teacher cache at {CACHE_DIR}", flush=True)

    # 4. Run Stage 2 BF16 LoRA KD+CE (slices 128 -> 96 experts directly onto GPU, applies Stage 1 routers)
    plan_path = WORK_DIR / "plan.json"
    routers_path = WORK_DIR / "routers.safetensors"

    cmd = [
        sys.executable,
        "-m",
        "prune_lab.cli.main",
        "recover-lora",
        "--config",
        str(cfg_path),
        "--student",
        MODEL_ID,
        "--plan",
        str(plan_path),
        "--init-routers",
        str(routers_path),
        "--data",
        str(data_path),
        "--teacher-cache",
        str(CACHE_DIR),
        "--output-dir",
        str(OUT_DIR),
    ]
    run_cmd(cmd, env=env)

    # 5. Summary of artifacts ready to download
    print("\n=== Stage 2 Artifacts Ready for Download ===", flush=True)
    for name in (
        "lora_adapter.safetensors",
        "routers.safetensors",
        "lora_adapter_config.json",
        "lora_kd_metrics.json",
    ):
        p = OUT_DIR / name
        if p.exists():
            print(f"  {p} ({p.stat().st_size / (1024**2):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
