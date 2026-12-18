# prune-lab

単一 GPU（省 VRAM）環境で大規模 MoE（Mixture-of-Experts）LLM のエキスパートを **HOPE（Higher-Order Pruning of Experts）** により枝刈りし、標準 Hugging Face 形式（`llama.cpp` / `vLLM` 互換）として出力するパイプラインです。

詳細な設計仕様は [docs/design.md](docs/design.md) を参照してください。

## 主な特徴
* **層順次ストリーミング基盤**: `safetensors.safe_open` + `meta` デバイス単層ロード、長さバケット化バッチ、フラット `ActivationStore`（RAM / ピンポン `memmap` 両対応）。
* **HOPE 2次共起枝刈り**: GPU ベクトル化 `float64` 共起行列 $F$、未到達エキスパート優先削除、連続緩和 QP（PGD / SciPy / OSQP）＋ 1-swap 局所探索。
* **Super Experts 自動保護**: Su et al. (ICLR 2026) 基準（$a_{l,e} > P_{99.5}(\mathcal{A}) \land a_{l,e} > 0.1 a_{\max}$）による大域検出。
* **2つの実行モード**: 逐次2パス（`sequential`）と 1パス統計キャッシュ分離（`cached`: `calibrate` → `solve` → `run`）の両対応。
* **マルチアーキテクチャ設計**: `ModelAdapter` パターンにより拡張可能（第1弾: `Qwen3MoeAdapter` — 個別エキスパート形式・3D融合形式の自動判別＆元レイアウト維持）。
* **ロックなし設定**: YAML 設定のロック・ハッシュ制限なし。自由に編集・CLI 上書き・層単位 `--resume` 可能。

## クイックスタート

```bash
# 依存インストール
uv sync

# 1. 校正データの準備（400万トークン・streaming=True・Harmony/<think>対応）
uv run prune-lab prepare-data --config configs/data_llmjp41_4m.yaml

# 2A. 逐次2パスで本番枝刈り
uv run prune-lab run --config configs/prune_llmjp41.yaml --mode sequential --prune-ratio 0.25

# 2B. 1パス統計キャッシュ分離で複数削減率を試行
uv run prune-lab calibrate --config configs/prune_llmjp41.yaml
uv run prune-lab solve --stats-dir runs/llmjp41_hope_25pct/stats --prune-ratio 0.375 -o plan_375.json
uv run prune-lab run --config configs/prune_llmjp41.yaml --mode cached --plan plan_375.json

# 3. 結果確認・省VRAMゼロ枝刈り検証
uv run prune-lab inspect runs/llmjp41_hope_25pct
uv run prune-lab verify --orig <orig_model> --pruned runs/llmjp41_hope_25pct/model --zero-prune-check

# 4. 軽量ベンチマーク評価（Tier 1: PPL/KL、Tier 2: llama-server / vLLM API）
uv run prune-lab prepare-data --config configs/data_llmjp41_eval_heldout.yaml
uv run prune-lab eval --mode teacher-cache --orig <orig_model> --eval-data data/eval_heldout_llmjp41_80k.parquet --teacher-cache runs/eval_teacher_80k.npz
uv run prune-lab eval --mode ppl --pruned runs/llmjp41_hope_25pct/model --eval-data data/eval_heldout_llmjp41_80k.parquet --teacher-cache runs/eval_teacher_80k.npz -o runs/eval_ppl_25pct
uv run prune-lab eval --mode api --config configs/eval_llmjp41_light.yaml --api-base http://localhost:8080/v1 -o runs/eval_api_25pct
uv run prune-lab eval --mode compare --base runs/eval_api_orig/eval_results.json --candidate runs/eval_api_25pct/eval_results.json
```

## テスト

```bash
uv run pytest -v
uv run ruff check src tests
```
