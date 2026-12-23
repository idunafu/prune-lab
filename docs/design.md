# prune-lab 設計仕様書（MoE Expert Pruning with HOPE）

本書は、単一 GPU 環境において大規模 MoE（Mixture-of-Experts）LLM のエキスパートを **HOPE（Higher-Order Pruning of Experts）** により枝刈りするツール `prune-lab` の設計・実装仕様書です。

> 参考資料: 初期コンセプトおよび論文・数式リファレンスは [old/moe_pruning_agent_spec.md](old/moe_pruning_agent_spec.md) を参照してください。本書では本プロジェクトで確定したアーキテクチャ・データセット・CLI・運用仕様を定義します。

---

## 1. プロジェクトゴールと基本方針

### 1.1 ゴール
1. **初期ターゲット**: [`llm-jp/llm-jp-4.1-32b-a3b-thinking`](https://huggingface.co/llm-jp/llm-jp-4.1-32b-a3b-thinking)（アーキテクチャ: `qwen3_moe`）を単一 GPU で高精度に枝刈りする。
2. **マルチアーキテクチャ拡張性**: 今後さまざまな MoE アーキテクチャ（DeepSeek-V2/V3 系、Mixtral、GLM-4 MoE 等）を試せるよう、モデル固有処理を `ModelAdapter` として疎結合に分離する。
3. **既存推論エンジンでの即動作を最優先**: デフォルト出力は **標準 Hugging Face 形式（全層均一削減・物理スライス・`config.json` 更新）** とし、無改造の **`llama.cpp` / `vLLM`** でそのまま動かせることを第一目標とする。
4. **将来のエンジン改造・研究への拡張口**: 非均一層別削減や `Keep-Scale Rerouting` / `Tilted Novice` 等を後から試せるよう、枝刈りメタデータ（`pruning_manifest.json`）およびアダプタの置換フックを設計に含める。

### 1.2 スコープの明確な切り分け
* **自前実装する範囲**:
  * 校正データセットのストリーミング収集・ブレンド・テンプレート適用・マスク生成 (`prepare-data`)
  * 省 VRAM 層順次ストリーミング実行基盤（`sequential` 2パス / `cached` 1パス両対応）
  * **HOPE**（2次共起相互作用行列 $F$ の集計＋QP ソルバ）
  * **Super Experts 自動保護**＋Shared Experts / Dense 層保護
  * 標準 HF `safetensors` 書き出し・分析レポート・検証スモークテスト
* **外部ツールへ委譲する範囲**:
  * **重み量子化（PTQ）**: 枝刈り後の BF16 HF チェックポイントを `llama.cpp`（`convert_hf_to_gguf.py` → `llama-imatrix` → `llama-quantize`）や `llm-compressor` / `AutoRound` に渡す。枝刈り後モデルで imatrix / キャリブレーションを行うため、「枝刈り後の到達分布で量子化する」原則も自然に満たせる。
  * **回復学習（Recovery）**: まずは **Training-free（HOPE 単体）** で実測する。必要になった場合のみ、既存フレームワーク（QLoRA 等）の利用、または単層ループ内の軽量 `layerwise_healing` の追加を検討する。
  * **1次ベースライン比較（REAP / SGE / MAN 等）**: 初期実装ではスコープ外とし、HOPE に集中する。

---

## 2. 想定環境とメモリ設計

### 2.1 基準マシン環境（実測）
| 項目 | スペック | 設計上の意味 |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090 (VRAM 32 GB) | Blackwell (sm_120) のため PyTorch は CUDA 12.8+ 対応版を使用。 |
| **CPU / RAM** | 32 threads / 123 GiB (空き ~118 GiB) | 隠れ状態バッファ $H$ が RAM に丸ごと載る。 |
| **SSD** | 約 1.5 TB | 元モデル・校正データ・出力モデルの保存先および `memmap` 退避先。 |
| **Python** | Python 3.12 + `uv` | `pyproject.toml` ベースで依存・CLI エントリポイントを管理。 |

### 2.2 初期ターゲットモデルの構成とメモリ見積もり
`llm-jp/llm-jp-4.1-32b-a3b-thinking`（`qwen3_moe`）:
* 総パラメータ: ~32.1B（Active ~3.8B）/ BF16 全体約 64 GB
* 層数: **32 層** / `hidden_size`: **2,560** / Attention Heads: 40
* エキスパート: **128 routed experts / top-8**（Shared Expert なし、Top-k 再正規化あり）
* 語彙サイズ: **196,608** / コンテキスト長: 65,536
* チャット形式: **OpenAI Harmony 形式**（`analysis` / `commentary` / `final` チャネル、`reasoning_effort` 指定）

**メモリ試算**:
* **単層 BF16 重み**: 約 **1.9〜2.0 GB** → RTX 5090 (32 GB) に1層丸ごと余裕で収まる（KV キャッシュ不要の Prefill のため、大きなミニバッチで高速に処理可能）。
* **隠れ状態バッファ $H$**: 400万トークン × `2560` × BF16 (2 bytes) = **約 20.5 GB** → 空き RAM 118 GB に余裕で収まる。

### 2.3 層順次ストリーミング基盤と `ActivationStore`
HF の `device_map="auto"` によるバッチごとのオフロードは禁止し、以下の設計で固定する。

* **ループ構造**: 外側ループをレイヤー $l \in \{0, \dots, L-1\}$、内側ループを校正ミニバッチ $b$ とする。
* **単層遅延ロード**: `safetensors.safe_open` と `model.safetensors.index.json`（単一ファイルの場合は直接 `model.safetensors`）を使い、`meta` デバイス上に構築した単層モジュールへ第 $l$ 層のテンソルのみを GPU（BF16）へ直接ロードする。完了後に `del layer` + `torch.cuda.empty_cache()`。
* **非レイヤー重みと RoPE の扱い**:
  * 最初に `embed_tokens` のみを GPU へロードして初期隠れ状態 $H$ を生成し、解放する。
  * `rotary_emb`（`cos, sin` の `position_embeddings`）はモデルの `config.json` から単体で構築し、各層フォワードへ渡す。
  * 最終層の `model.norm` および `lm_head`（`tie_word_embeddings: true` の場合は `embed_tokens` と共有）は枝刈り対象外とし、出力 HF チェックポイントへ無変更で引き継ぐ。
* **可変長バッチ処理（パディング無駄・クロスサンプル汚染の防止）**:
  * 異なるサンプルを単純連結（パッキング）するとクロスサンプルで Attention が混ざるため、**1サンプル＝1系列**（上限 `max_seq_len` で切捨て／分割）を維持する。
  * ミニバッチ構築時は**長さバケット化（Length Bucketing）**で近い長さのサンプルを束ね、バッチ内のみ最小限のパディング＋ `attention_mask` を付与して標準フォワードと 100% 整合させる。
* **`ActivationStore` 抽象化（フラット保持＋再開対応）**:
  * 隠れ状態 $H$ はパディング部分を保存せず、**フラットな `(total_valid_tokens, hidden_size)` (BF16) と `sample_offsets`** で保持する（これにより 400万トークンで厳密に約 20.5 GB に収まる）。
  * `backend: ram`（デフォルト）: ホスト RAM 上でインプレース更新し最高速で処理する。
  * `backend: memmap`: NVMe SSD 上の `numpy.memmap` を使用。
  * `backend: auto`: `resume: false` かつ推定サイズ $\le$ 空き RAM × 0.6 なら `ram`、それ以外は `memmap`。
  * **`sequential` モード + `resume: true` 時の安全性**: RAM 上の $H$ はクラッシュ時に消失するため、`sequential` かつ `resume: true` の場合は **ピンポン2面の `memmap`（`H_a.mmap` / `H_b.mmap`、計約 41 GB）** を自動使用し、第 $l$ 層完了時に `checkpoint_state.json` を原子更新することで破損なく任意層から再開可能にする。
* **将来の超大規模モデル向け拡張口（Expert Chunking）**:
  * 1層が VRAM に収まらないモデル（例: DeepSeek-V3 671B 級）向けに、アダプタ側の `forward_layer` 内で `expert_chunk_size` オプションを受け取れるインターフェースを最初から定義しておく（`null` のときは一括実行）。

---

## 3. パッケージ構成とマルチアーキテクチャ設計

### 3.1 ディレクトリ構成案
```text
prune-lab/
├── pyproject.toml
├── docs/
│   └── design.md               # 本設計書
├── configs/
│   ├── data_llmjp41_4m.yaml    # 400万トークン校正データ配合テンプレート
│   └── prune_llmjp41.yaml      # llm-jp-4.1-32b-a3b-thinking 枝刈り設定テンプレート
├── src/prune_lab/
│   ├── cli/                    # Click / Typer によるサブコマンド群
│   │   ├── main.py
│   │   ├── prepare_data.py
│   │   ├── calibrate.py
│   │   ├── solve.py
│   │   ├── run.py
│   │   ├── inspect_cmd.py
│   │   └── verify.py
│   ├── config/                 # Pydantic 設定モデル（ロック機構は持たない）
│   │   ├── data_config.py
│   │   └── prune_config.py
│   ├── adapters/               # モデルアーキテクチャ差分吸収層
│   │   ├── base.py             # ModelAdapter Protocol / ABC, LayerSpec
│   │   ├── registry.py         # config.model_type からの自動解決
│   │   └── qwen3_moe.py        # Qwen3MoeAdapter（第1弾実装）
│   ├── data/                   # 校正データ準備・テンプレート・マスク
│   │   ├── schema.py           # モデル非依存の中間レコード定義
│   │   ├── loaders.py          # HF streaming / ローカル JSONL ローダ＆正規化
│   │   ├── rendering.py        # apply_chat_template + assistant_mask 生成（Harmony / <think> / raw 対応）
│   │   └── dataset.py          # 固定化済み Parquet の読み込み・バッチ化
│   ├── engine/                 # 層順次ストリーミング実行エンジン
│   │   ├── safetensors_io.py   # 単層遅延ロード＆シャード書き出し
│   │   ├── activation_store.py # RAM / memmap 抽象化
│   │   ├── runner.py           # sequential (2パス) / cached (1パス) / super_expert 事前プロファイル
│   │   └── checkpoint.py       # 層単位の途中再開（resume）管理
│   ├── hope/                   # HOPE アルゴリズム本体
│   │   ├── accumulator.py      # float64 共起行列 F・down_proj 最大絶対値・到達回数集計
│   │   ├── qp_solver.py        # 連続緩和 QP + 丸め（保護制約付き）
│   │   └── schedule.py         # uniform（デフォルト）/ 将来用 layer_ratios・trapezoid
│   ├── guards/                 # 保護ガード
│   │   └── super_experts.py    # Su et al. (ICLR 2026) 基準の自動検出
│   ├── export/                 # モデル書き出し・レポート
│   │   ├── hf_exporter.py      # config.json / tokenizer / safetensors / pruning_manifest.json 出力
│   │   └── report.py           # Markdown / JSON レポート生成
│   └── verify/                 # 検証ツール
│       ├── zero_prune.py       # ratio=0.0 ロジット一致テスト
│       └── smoke_eval.py       # 多面的スモーク生成チェック
└── tests/                      # 合成ミニ qwen3_moe による自動テスト群
```

### 3.2 `ModelAdapter` インターフェース設計
新しい MoE アーキテクチャを追加する際、コア側を変更せずに `adapters/<arch>.py` を1ファイル追加するだけで済むよう、以下の責務を `ModelAdapter` に集約する。

```python
class ModelAdapter(Protocol):
    model_type: str

    def get_num_layers(self) -> int: ...
    def get_hidden_size(self) -> int: ...
    def is_moe_layer(self, layer_idx: int) -> bool: ...
    def get_num_routed_experts(self, layer_idx: int) -> int: ...
    def get_routing_policy(self) -> Literal["renormalize", "keep_scale"]: ...

    def load_embeddings(self, reader: SafetensorsReader, device: torch.device) -> nn.Module: ...
    def build_rotary_emb(self, device: torch.device) -> nn.Module: ...
    def load_layer(self, layer_idx: int, reader: SafetensorsReader, device: torch.device) -> nn.Module: ...
    def load_final_norm_and_lm_head(
        self, reader: SafetensorsReader, device: torch.device
    ) -> tuple[nn.Module, nn.Module]: ...
    def get_non_layer_weight_keys(self, reader: SafetensorsReader) -> list[str]: ...

    def forward_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        collect_stats: bool = False,
        token_mask: torch.Tensor | None = None,
        expert_chunk_size: int | None = None,
    ) -> LayerForwardOutput:
        """
        LayerForwardOutput には以下を含む:
        - hidden_states: 次層への出力テンソル
        - topk_indices: (M, k)  ※token_mask==1 のトークン位置のみ
        - topk_weights: (M, k)  ※ルーターが実際に適用したゲート重み g_i(x)
        - expert_output_norms: (M, k)  ※各選択エキスパートの down_proj 出力 ||f_i(x)||_2
        - expert_max_abs: (E,)  ※バッチ内（全有効トークン対象）の各エキスパート down_proj 出力最大絶対値
        """

    def prune_layer(
        self,
        layer: nn.Module,
        keep_indices: list[int],
        replacement_mode: Literal["physical_slice", "keep_scale", "tilted_novice"] = "physical_slice",
    ) -> tuple[nn.Module, dict[str, torch.Tensor]]: ...

    def update_config(self, orig_config: dict, plan: PruningPlan) -> dict: ...
```

**`Qwen3MoeAdapter` の具体仕様（第1弾）**:
* `config.json` の `model_type == "qwen3_moe"` にマッチ。
* `mlp_only_layers` / `decoder_sparse_step` を参照し、Dense 層は自動的に枝刈り対象外とする。
* `norm_topk_prob` を読み取り、`True` の場合は標準の `renormalize`（`physical_slice`）を採用。
* **重みキー形式の自動判別**: チェックポイントの `safetensors` キーが個別エキスパート形式（`mlp.experts.{e}.{gate,up,down}_proj.weight`）か、3D 融合テンソル形式（`mlp.experts.gate_up_proj` 等）かを自動検出し、**元のチェックポイントと同一のキー構造を保ったまま**物理スライスして書き出す（`llama.cpp` / `vLLM` 互換性を損なわないため）。
* 物理スライス時は `mlp.gate.weight` の行およびエキスパート重みを `keep_indices` 順に詰め直し、`config.json` の `num_experts` を残存数へ更新する。

---

## 4. HOPE アルゴリズム・実行モード・保護ガード

### 4.1 2つの実行モード（両方サポート）

| モード | フロー | メリット | 推奨用途 |
| :--- | :--- | :--- | :--- |
| **`sequential`（逐次2パス）** | ①軽量事前プロファイル（Super Experts確定） → ②各層 $l$ で「パス1: 統計収集 → QP解法 → 物理スライス → パス2: 枝刈り後レイヤーで $H$ 更新 → 書き出し」 | 前層の枝刈り誤差を次層の統計に厳密に反映でき、特に高削減率で高精度。 | 本番モデルの最終書き出し。 |
| **`cached`（1パス統計キャッシュ分離）** | ①`calibrate`: 未枝刈りのまま全層の $F_l$・$a_{l,e}$・到達回数を `stats/` へ保存 → ②`solve`: 任意の削減率で QP を数秒で解いて `plan.json` 生成 → ③`run --mode cached --plan ...`: 計画に従い書き出し | 重いフォワード1回分で、削減率（25%/37.5%/50%）や保護条件を何パターンも数秒で試行・比較可能。 | 削減率探索・分析・高速プロトタイピング。 |

### 4.2 HOPE の定式化とソルバ
各 MoE 層（ルーティング対象エキスパート数 $E$）において、`assistant_mask == 1` を満たすトークン $x$ で活性化された Top-$k$ 集合を $T(x)$、ゲート重みを $g_i(x)$、エキスパート出力（`down_proj` 出力）の L2 ノルムを $\|f_i(x)\|_2$ とする。

* **共起相互作用行列 $F \in \mathbb{R}^{E \times E}$（`float64` 集計・GPU ベクトル化）**:
  * ミニバッチ内の対象トークン（`assistant_mask == 1`、件数 $M$）について、密な重み行列 $V \in \mathbb{R}^{M \times E}$（選択された Top-$k$ 位置に $g_i(x) \|f_i(x)\|_2$、他は $0$）と活性指示行列 $B \in \{0, 1\}^{M \times E}$ を GPU 上で構築し、行列積2発で高速加算する：
    $$W \mathrel{+}= V^\top V \quad (\text{float64}), \qquad C \mathrel{+}= B^\top B \quad (\text{int64 / float64})$$
  * 層の全バッチ終了後に $F_{i,j} = W_{i,j} / C_{i,j}$（$C_{i,j} = 0$ の要素は $0$）を算出する。
* **2次計画問題（QP）・未到達エキスパート処理・丸め＋局所探索**:
  * **未到達エキスパート（$C_{i,i} = 0$）の扱い**: 校正データで一度も発火しなかったエキスパート（かつ保護対象外）は、QP に渡す前に優先削除枠へ確定計上し、残りの削除枠のみを到達済みエキスパート上で解く（ゼロ固有値による数値不定を防ぐ）。
  * 削除数 $|P_l| = E - E_{\text{keep}}$ と保護集合 $\mathcal{S}_{\text{protected}}$ に対し、
    $$\min_{p \in [0, 1]^E} \; p^\top F p \quad \text{s.t.} \quad \sum_{k=1}^E p_k = |P_l|, \quad p_s = 0 \; (\forall s \in \mathcal{S}_{\text{protected}})$$
    を連続緩和 QP として解く。
  * **ソルバと丸め**:
    * 数値安定性のため $F$ を対称化 $F \leftarrow \frac{1}{2}(F + F^\top)$ し、微小な負の固有値がある場合は対角シフトまたは PSD 射影（設定切替可）を適用。
    * デフォルトは射影勾配法（単体制約への Euclidean projection）および `scipy` / `osqp` をサポートし、`E=128`〜`512` 規模を決定論的に解く。
    * 連続解 $p^*$ のうち保護対象を除いた上位 $|P_l|$ 個を初期整数解として丸めた後、**1-swap 局所探索**（削除集合の1個と非保護残存集合の1個を入れ替えて $p^\top F p$ が厳密に減少するなら交換、収束まで反復）を実行して離散解の品質を確定させる。

### 4.3 必須保護ガード
1. **Shared Experts / Dense 層の無条件保護**: アダプタの `is_moe_layer(l)` が `False` の層、および Shared Expert モジュールは一切触らない。
2. **Super Experts 自動保護（Su et al., ICLR 2026 準拠）**:
   * 各層・各エキスパートの `down_proj` 出力要素の最大絶対値 $a_{l,e} = \max_{x, c} |f_{l,e,c}(x)|$ を集計（こちらは全トークン対象で記録し、attention sink 等のプレフィックス起因の巨大活性も見逃さない）。
   * 全層の大域集合 $\mathcal{A} = \{a_{l,e}\}_{l,e}$ に対し、以下を満たすエキスパートを Super Expert として $\mathcal{S}_{\text{protected}}$ に追加する：
     $$a_{l,e} > P_{99.5}(\mathcal{A}) \quad \text{かつ} \quad a_{l,e} > 0.1 \, a_{\max}$$
   * **`sequential` モードでの大域判定**: Super Experts はデータ非依存で少量入力から安定検出できる性質を利用し、`sequential` 実行の冒頭に**軽量事前プロファイル**（全カテゴリから層化抽出したデフォルト `32,768` トークンだけ全層を1周し $a_{l,e}$ のみ計測）を実行して全層の `super_experts.json` を先に確定する。
   * **保護数と削除枠の整合性**: ある層で $|\mathcal{S}_{\text{protected}}| > E_{\text{keep}}$ となった場合は即座に明確なエラーで通知する（または `max_per_layer` で自動保護数に上限を設ける）。
   * 設定 YAML で `percentile`（デフォルト `99.5`）、`max_ratio`（デフォルト `0.1`）、`max_per_layer`（安全上限）、`manual_protect`（層ごとの手動指定）、`enabled: false` を自在に変更可能。
3. **層別削減スケジュール**:
   * **デフォルト (`uniform`)**: 全 MoE 層で同一の残存エキスパート数（例: 128 → 96 / 80 / 64）。`llama.cpp` / `vLLM` でそのまま動作する。
   * **拡張 (`trapezoid` / `custom_per_layer`)**: 入出力層の削減率を緩和する非均一スケジュールもコード上はサポートし、`pruning_manifest.json` へ記録する（標準互換外である旨の警告をログ出力）。

---

## 5. 校正データセット設計（400万トークン・Thinking / Harmony 対応）

### 5.1 モデル非依存の中間スキーマとテンプレート適用
`prepare-data` は各公開データセットの多様なカラム形式をまず共通の中間スキーマへ正規化し、対象モデルのトークナイザーでレンダリングする。

* **中間スキーマ**:
  * **対話・Thinking 形式 (`chat`)**: `messages`（`system` / `developer` / `user` / `assistant` / `tool`）、各アシスタントターンの `thinking`（思考テキスト）、`tool_calls`、`tools`（関数定義）、任意の `reasoning_effort`（`low` / `medium` / `high`）。
  * **生テキスト形式 (`raw_text`)**: 多言語 Wikipedia / Web 文書・小説地の文など、`text` 単体。
* **`llm-jp-4.1-32b-a3b-thinking`（OpenAI Harmony 形式）でのレンダリング**:
  * モデルの公式 `tokenizer.apply_chat_template` を使用し、Harmony 構造（`analysis` チャネルに `thinking`、`commentary` にツール呼び出し、`final` に最終回答）へ変換する。
  * 元データに `<think>...</think>` が含まれる外部データセットは、正規化時に `thinking` フィールドへ自動分離してから対象モデルのテンプレートへ流し込む（これにより `<think>` データも Harmony 形式へ正しく変換される）。
* **`assistant_mask` の生成ルールと検証**:
  * フォワード計算自体は全トークンで行う。
  * HOPE 共起行列 $F$ の集計対象（`assistant_mask == 1`）は以下とする：
    * `chat` 形式: **アシスタントの思考ブロック（`analysis` / `<think>` 本文）＋ツール呼び出し＋最終応答の本文トークン**のみ `1`。システムプロンプト、ユーザー入力、チャットテンプレートの定型制御トークンは `0`。
    * `raw_text` 形式: BOS / EOS 等の特殊トークンを除いた全本文トークンを `1`。
  * **マスク品質の自動検証**: `prepare-data` 完了時に、カテゴリ別の有効トークン数・マスク率（`masked / total`）サマリーに加え、各ソース数件分の「マスク対象トークンをハイライトしたデバッグダンプ（`mask_preview.txt`）」を出力し、Harmony / `<think>` の境界ズレを目視確認できるようにする。

### 5.2 ストリーミング取得とトークン予算管理
* 大規模データセット（Nemotron / FineWiki / FineWeb-2 等）を丸ごとダウンロードしないよう、Hugging Face `datasets` の **`streaming=True`** を基本とする（ゲート付きリソース用に `HF_TOKEN` 環境変数に対応）。
* 各ソースに対して **トークナイズ後の実トークン数（および `assistant_mask==1` の有効トークン数）** をカウントし、目標トークン数に達した時点で取得を打ち切る。
* 系列長上限（デフォルト `max_seq_len: 4096`）を超える長大サンプルは分割または切捨てし、**1サンプル＝1レコード**（パッキングなし）でローカルの固定データセット（Parquet：`input_ids`, `assistant_mask`, `seq_len`, `source_name`, `category`, `language`）として保存する。

### 5.3 推奨データセット配合案（合計 400万トークン）

**`llm-jp` 系（日本語思考・Harmony 分布の核）＋ `nvidia/Nemotron` 系（エージェント・SWE・コード・欧米多言語の核）** を2大柱とし、不足する日本語創作と中・韓・露ベースを補完する。

| カテゴリ枠 | 目標比率 / トークン数 | 言語内訳 | 採用候補データセット（Hugging Face） | 選定理由・注意点 |
| :--- | :--- | :--- | :--- | :--- |
| **① エージェント・Tool Use** | 27.5%<br>(~110万 tok) | 日 ~45万<br>英 ~65万 | **日**: `llm-jp/llm-jp-4.1-thinking-sft-data`（Tool Calling 枠）<br>`DataPilot/Function-Calling-Japanese-Dataset`<br>**英**: `nvidia/Nemotron-SFT-Agentic-v4` (または `v2`)<br>`nvidia/Open-SWE-Traces` (または `nebius/SWE-rebench-openhands-trajectories`) | 日本語・英語のマルチターン Tool Call、JSON 構造、OpenHands による長文脈状態追跡を保護。 |
| **② コーディング** | 25.0%<br>(~100万 tok) | 日 ~25万<br>英 ~75万 | **日**: `llm-jp/llm-jp-4.1-thinking-sft-data`（コード枠）<br>`ronantakizawa/python-code-instructions-japanese`<br>**英**: `nvidia/Nemotron-Post-Training-Dataset-v2` (`code`)<br>`allenai/Dolci-Think-SFT-Python` | 思考付き実装・デバッグ・アルゴリズム解説を幅広く網羅。 |
| **③ クリエイティブライティング** | 25.0%<br>(~100万 tok) | 日 ~75万<br>英 ~25万 | **日**: `Aratako/Japanese-Creative-Writing-GLM4.5`<br>`Aratako/Japanese-Creative-Writing-39.6k`<br>`Aratako/Synthetic-Japanese-Roleplay-SFW-DeepSeek-V3-0324-20k-formatted`<br>**英**: `Dampfinchen/Creative_Writing_Multiturn` | 日本語の文体・情景描写・心理描写・キャラ口調の多様性を厚く保護。思考なし／ありの自然な混在にも寄与。 |
| **④ 汎用知識・推論・多言語** | 22.5%<br>(~90万 tok) | 日 ~25万<br>英 ~15万<br>他 ~50万 | **日/英**: `llm-jp/llm-jp-4.1-thinking-sft-data`（汎用/STEM, `reasoning_low`/`medium` 混合）<br>`nvidia/Nemotron-Post-Training-Dataset-v2` (`chat`, `stem`)<br>**他言語**: `nvidia/Nemotron-Post-Training-Dataset-v2` (`multilingual_de/fr/es/it`)<br>`HuggingFaceFW/finewiki` (`zh`, `ko`, `ru` 等) | モデル本来の分布維持＋中・韓・露・欧米言語の文字化け・英語暴走防止。※Nemotron の多言語は思考が英語の場合があるため、日本語思考の主力は LLM-jp 系に任せる。 |

> **Thinking あり／なしの比率**: 基本は Thinking あり（思考過程込み）を主力としつつ、`llm-jp-4.1-thinking-sft-data` の `reasoning_low` 枠や創作・多言語 `raw_text` 枠（必要なら `llm-jp/llm-jp-instructions` を少量）を混ぜることで、短思考・直接応答経路も自然に保護する。

---

## 6. CLI・設定ファイル・出力レイアウト設計

### 6.1 設定管理ポリシー（重要）
* **config ロック機能は一切実装しない**。
  * 設定ファイルのハッシュ検証による実行拒否・resume 拒否、lockfile 生成、編集制限は行わない。
  * すべての YAML 設定はいつでも自由に編集・CLI 引数で上書きして再実行・途中再開できるものとする。
  * 再現性のための参考記録として、実行時点の有効設定を `config.snapshot.yaml` として出力ディレクトリに保存するのみ（これを理由に実行をブロックしない）。
* **モデル指定と認証**:
  * `model_id` は Hugging Face Hub ID とローカルディレクトリパスの両方を透過的に受け付ける。
  * ゲート付きモデル／データセットは標準の `HF_TOKEN` 環境変数を利用する。

### 6.2 サブコマンド一覧

```bash
# 1. 校正データの準備（ストリーミング取得 → テンプレート適用 → マスク付与 → Parquet保存）
uv run prune-lab prepare-data --config configs/data_llmjp41_4m.yaml \
  [--output data/calib_llmjp41_4m.parquet] [--max-tokens 4000000]

# 2. [1パスキャッシュ方式] 全層の HOPE 統計 (F行列・最大活性) のみ収集して保存
uv run prune-lab calibrate --config configs/prune_llmjp41.yaml \
  [--stats-dir runs/exp01/stats]

# 3. [1パスキャッシュ方式] 保存済み統計から QP を解いて削除計画 plan.json のみ生成（数秒）
uv run prune-lab solve --stats-dir runs/exp01/stats \
  --prune-ratio 0.25 [--schedule uniform] [--output runs/exp01/plan_25.json]

# 4. 本番枝刈り＆HFモデル出力（逐次2パス / キャッシュ計画適用の両方に対応）
uv run prune-lab run --config configs/prune_llmjp41.yaml \
  [--mode sequential|cached] [--prune-ratio 0.25] [--plan path/to/plan.json] [--resume]

# 5. 結果・Super Experts・層別削除計画の可視化
uv run prune-lab inspect runs/exp01 [--format table|markdown|json]

# 6. 検証（ゼロ枝刈り一致テスト・多面的生成スモークテスト）
uv run prune-lab verify --orig <orig_model_path> --pruned <pruned_model_path> \
  [--zero-prune-check] [--smoke-prompts configs/smoke_prompts.yaml]

# 7. 軽量ベンチマーク評価（Tier 1: PPL/KL、Tier 2: llama-server/vLLM API、結果比較）
uv run prune-lab eval --mode teacher-cache --orig <orig_model_path> --eval-data data/eval_heldout_llmjp41_80k.parquet --teacher-cache runs/eval_teacher_80k.npz
uv run prune-lab eval --mode ppl --pruned <pruned_model_path> --eval-data data/eval_heldout_llmjp41_80k.parquet --teacher-cache runs/eval_teacher_80k.npz -o runs/eval_ppl
uv run prune-lab eval --mode api --config configs/eval_llmjp41_light.yaml --api-base http://localhost:8080/v1 -o runs/eval_api
uv run prune-lab eval --mode compare --base runs/eval_api_orig/eval_results.json --candidate runs/eval_api/eval_results.json
```

### 6.3 設定 YAML スキーマ例

#### `configs/data_llmjp41_4m.yaml`（校正データ準備用）
```yaml
model_id: llm-jp/llm-jp-4.1-32b-a3b-thinking
output_path: data/calib_llmjp41_4m.parquet
seed: 42
max_seq_len: 4096
count_basis: total_tokens   # total_tokens | masked_tokens
default_reasoning_effort: medium

sources:
  - name: llmjp41_tool
    repo_id: llm-jp/llm-jp-4.1-thinking-sft-data
    subset: null            # 実スキーマ確認後にフィルタ条件を指定
    split: train
    streaming: true
    format: chat
    category: agent_tool
    language: ja
    target_tokens: 300000

  - name: nemotron_agentic
    repo_id: nvidia/Nemotron-SFT-Agentic-v4
    split: train
    streaming: true
    format: chat
    category: agent_tool
    language: en
    target_tokens: 400000

  - name: finewiki_zh
    repo_id: HuggingFaceFW/finewiki
    subset: zh
    split: train
    streaming: true
    format: raw_text
    category: multilingual_base
    language: zh
    target_tokens: 100000
  # ... 各カテゴリ・言語ソースを列挙
```

#### `configs/prune_llmjp41.yaml`（枝刈り実行用）
```yaml
model_id: llm-jp/llm-jp-4.1-32b-a3b-thinking
calibration_data: data/calib_llmjp41_4m.parquet
output_dir: runs/llmjp41_hope_25pct

execution:
  mode: sequential          # sequential (2パス) | cached (1パス統計分離)
  dtype: bfloat16
  batch_size: 4             # VRAM 32GB に合わせて調整
  activation_store: auto    # auto | ram | memmap
  memmap_dir: null          # memmap 時の保存先（デフォルトは output_dir/.tmp）
  expert_chunk_size: null   # 超大規模モデル用フォールバック（32Bでは null）
  resume: false             # 完了済み層の出力から再開

pruning:
  method: hope
  target_prune_ratio: 0.25  # 128 experts -> 96 experts
  schedule: uniform         # uniform (標準互換) | trapezoid | custom
  replacement_mode: physical_slice  # physical_slice (標準互換) | keep_scale | tilted_novice
  qp_solver: pgd            # pgd | scipy | osqp

super_experts:
  enabled: true
  percentile: 99.5
  max_ratio: 0.1
  preprofile_tokens: 32768  # sequential モード時の事前プロファイル用トークン数
  max_per_layer: 4
  manual_protect: {}        # 例: {0: [12, 45]}

export:
  shard_size_gb: 4.5
  copy_tokenizer: true
  write_manifest: true
```

### 6.4 出力ディレクトリレイアウトと安全なシャード書き出し
```text
runs/llmjp41_hope_25pct/
├── config.snapshot.yaml        # 実行時の有効設定（参考ログ・ロックしない）
├── super_experts.json          # 検出・保護された Super Experts と最大活性値
├── stats/                      # 各層の F 行列・共起数・最大活性（calibrate / sequential で保存）
│   └── layer_000.npz ...
├── .layer_cache/               # 実行中の一時領域（1層1ファイルの原子書き出し・完了後自動削除）
│   ├── checkpoint_state.json   # 完了済み層番号・ピンポン memmap の現在面
│   └── layer_000.safetensors ...
├── plan.json                   # 全層の keep_indices / prune_indices / 保護理由 / QP目的値
├── report.md                   # 人間向けサマリー（削減前後のパラメータ数・保護一覧・偏り分析）
└── model/                      # 標準 HF 互換出力ディレクトリ（そのまま vLLM / llama.cpp へ渡せる）
    ├── config.json             # num_experts 等を更新済み
    ├── generation_config.json / chat_template.jinja / tokenizer.* 等（元モデルから全コピー）
    ├── model.safetensors.index.json
    ├── model-00001-of-XXXXX.safetensors
    └── pruning_manifest.json   # 将来のエンジン改造・監査用の詳細メタデータ
```

**書き出し・再開フロー**:
* 各層処理時は `.layer_cache/layer_{l:03d}.safetensors` へ一時ファイル経由で原子書き出しする（途中終了しても破損しない）。
* 全層完了後に `hf_exporter` が非レイヤー重み（`embed_tokens`, `model.norm`, `lm_head`）と各層テンソルを `shard_size_gb`（デフォルト 4.5 GB）単位の標準 HF シャードへ結合し、元モデルの付随ファイル（`tokenizer*`, `generation_config.json`, `chat_template.jinja`, `special_tokens_map.json` 等）をコピーして完了とする。

---

## 7. 後段ツール連携（llama.cpp / vLLM）と検証方針

### 7.1 既存推論・量子化ツールへの受け渡し
標準互換（`schedule: uniform` + `replacement_mode: physical_slice`）で出力された `runs/.../model/` は以下のようにそのまま後段へ流せる。

* **`llama.cpp` での GGUF 変換・imatrix 量子化**:
  1. `convert_hf_to_gguf.py runs/.../model --outtype bf16 --outfile model-pruned-bf16.gguf`
  2. `llama-imatrix -m model-pruned-bf16.gguf -f calib_text.txt -o model-pruned.imatrix`（枝刈り後のルーティング分布で重要度行列を計算）
  3. `llama-quantize --imatrix model-pruned.imatrix model-pruned-bf16.gguf model-pruned-Q4_K_M.gguf Q4_K_M`
* **`vLLM` での推論・量子化**:
  * BF16 のまま、または `llm-compressor` / `AutoRound` で W4A16 (GPTQ/AWQ) や FP8 化したモデルを、Harmony パーサー設定付きで `vllm serve` に渡して起動。

### 7.2 テスト・検証チェックリスト
1. **ユニットテスト（合成ミニ `qwen3_moe` モデル）**:
   * `target_prune_ratio = 0.0` でパイプラインを通し、元モデルとロジットが誤差 $10^{-5}$ 以内で一致すること。
   * `sequential` と `cached` の両モードが完走し、削除エキスパートへの到達トークン数が厳密に `0` であること。
   * Super Experts 保護指定したエキスパートが QP 結果で必ず残存すること。
   * `ActivationStore` の `ram` / `memmap` 結果および途中再開（`--resume`）後の結果が一致すること。
2. **実モデルでの省 VRAM ゼロ枝刈り一致テスト（`prune-lab verify --zero-prune-check`）**:
   * 32B 級モデルを2体同時にロードすることはできないため、`verify` も**単層ストリーミングエンジン**を使用し、少数プロンプト（例: 8〜16サンプル）の最終ロジットを「元モデルで計算して CPU へ退避 → 解放 → 枝刈り後モデルで計算 → 最大絶対誤差を比較」する手順で 32GB VRAM 内に収める。
3. **実モデルスモークテスト（`prune-lab verify`）**:
   * ① Python 等のコード生成（構文・実行可能性）
   * ② マルチターン JSON Tool Call（Harmony 形式でのパース整合性）
   * ③ 日本語の長文創作生成（文体維持・語尾ループや英語混入がないか）
   * ④ Thinking プロセス（`analysis` → `final` 遷移が壊れていないか）
   * ⑤ 副次言語（中・韓・独・仏・西・露の短文応答で文字化けがないか）

### 7.3 標準ベンチマーク評価プロトコル（Tier 1 / Tier 2 / Tier 3）

実機での枝刈り率比較・量子化確認・回復学習の前後比較を行うため、評価を以下の 3 階層で運用する（すべて **LLM-as-a-Judge なし** の自動採点）。

1. **Tier 1（Held-out PPL / Top-K KL: `prune-lab eval --mode ppl`）**:
   * 80k トークンのホールドアウト検証セットで単層ストリーミング計測（~1.5 分/モデル）。枝刈り率スイープ（エルボー点確認）に使用。
2. **Tier 2（軽量 API ベンチ: `prune-lab eval --mode api`）**:
   * 6 タスク 158 問（`jcommonsenseqa` / `mmmlu_ja` / `mgsm_ja` / `humaneval` / `tool_call_light` / `creative_multilingual_light`）。FP8 SGLang 上で **約 1 分/モデル**。量子化劣化・ツール呼び出し・パーサ整合性の即時確認に使用。
3. **Tier 3（`swallow-evaluation-instruct` 標準代表 10 タスク）**:
   * `llm-jp-4.1` 公式評価と同一フレームワーク・同一設定（`reasoning_effort="high"`, `context_length=32768`）で全 6 カテゴリを網羅する本番比較セット。
   * 超長時間の複数サンプリングタスク（`lcb:codegeneration_v6` `N=10`, `aime_N32`, `swallow_jhumaneval` `N=10`）および巨大 QA 全件（JMMLU 7k / MMLU-ProX 各 11.7k）を除外・軽量化し、**1 モデル一晩（実測 約 7.2 時間）で完走**する構成とする。

#### 推奨推論サーバー設定（SGLang 1.0 / RTX 5090 32 GB / HOPE 25% + FP8）
* **FP8 量子化方式**: Fine-Grained Block-wise FP8（`float8_e4m3fn`, `weight_block_size: [64, 64]`, 動的 `1x64` 活性化量子化）。`moe_intermediate_size=960` が 128 で割り切れないため `[64, 64]` を採用し、`embed_tokens` / `lm_head` / `mlp.gate`（ルータ）/ Norm は BF16 を維持する（25% 枝刈り版で **23.86 GiB**）。
* **SGLang 起動オプション**:
  * `--trust-remote-code`（`llmjp4_tokenizer.py` による Harmony 特殊トークン空白混入の防止）
  * `--reasoning-parser gpt-oss`（`<|channel|>analysis` と `<|channel|>final` の自動分離）
  * `--kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.90 --context-length 32768`（KV キャッシュ **約 119k トークン**確保、長考時のリトラクト緩和）
* **認証**: `HF_HOME` をローカルキャッシュへ向ける場合、gated データセット（`llm-jp/jgpqa` 等）用に `HF_TOKEN_PATH="${HOME}/.cache/huggingface/token"` を併記する。

#### Tier 3 標準代表 10 タスク一覧と実測所要時間
条件：RTX 5090 1 枚、HOPE 25% 枝刈り + Block-wise FP8 `[64, 64]` + FP8 KV キャッシュ、`reasoning_effort="high"`、`temperature=0.6, top_p=0.95`（`HumanEval+` のみ `temperature=0.2, top_p=0.95`）。

| # | カテゴリ | タスク ID（`swallow-evaluation-instruct`） | 設問数 / 設定 | 実測所要時間（FP8 KV） | 備考 |
| :-: | :--- | :--- | :--- | ---: | :--- |
| 1 | **Math** | `swallow\|math_500\|0\|0` | 500 問（`N=1`, conc=28） | **1h 23m** | Pre 1h 26m / Post 1h 23m |
| 2 | **Math** | `swallow\|polymath_japanese:high\|0\|0` | 125 問（`N=1`, conc=28） | **1h 33m** | Pre 1h 41m / Post 1h 33m |
| 3 | **Science** | `swallow\|jgpqa:diamond\|0\|0` | 198 問（`N=1`, gated, conc=28） | **1h 05m** | Pre 1h 05m / Post 1h 05m |
| 4 | **Knowledge** | `swallow\|jemhopqa_cot\|0\|0` | 120 問（`N=1`, conc=32） | **11m** | BF16 KV 24m → FP8 KV で半減 |
| 5 | **Knowledge** | `swallow\|jamcqa\|0\|0`（一部） | `--max-samples 500`（`N=1`, conc=32） | **21m** | 先頭 500 問固定スライス |
| 6 | **Code** | `custom\|humanevalplus_n1\|0\|0`（`N=1`） | 164 問（`N=1`, `t=0.2`, conc=24） | **27m** | 標準 `N=10`（7h 15m）の 1/16 |
| 7 | **IF** | `swallow\|mifeval_ja\|0\|0` | 172 問（`N=1`, conc=32） | **34m** | BF16 KV 54m → FP8 KV で短縮 |
| 8 | **IF** | `swallow\|ifbench_singleturn\|0\|0` | 300 問（`N=1`, conc=32） | **1h 07m** | Pre 1h 11m / Post 1h 07m |
| 9 | **MT** | `swallow\|wmt20:en-ja\|0\|0` | 1,000 文（`N=1`, conc=32） | **15m** | Pre 19m / Post 15m |
| 10 | **MT** | `swallow\|wmt20:ja-en\|0\|0` | 993 文（`N=1`, conc=32） | **15m** | Pre 26m / Post 15m |
| | **合計** | **全 6 カテゴリ・10 タスク** | | **7h 12m** | 夜間 `tmux` 放置 1 回で完走（エラー 0） |

* **実装上の補足**:
  * `swallow-evaluation-instruct` 標準の `swallow|humanevalplus` は内部で `num_samples=10` 固定のため、`--custom-tasks` で `N=1`（`pass@1`）版ラッパーを指定して実行する。
  * `swallow|jamcqa` は全 2,309 問のうち先頭固定 `--max-samples 500`（同一スライス）で比較再現性を担保する（300 問にすれば ~15〜25 分まで短縮可能）。
  * さらに高速なスクリーニングが必要な場合は、`reasoning_effort="medium"` に落とすことで全体をおおよそ 1/2〜1/3（約 3〜4 時間）に短縮できる。

### 7.4 回復学習設計（2段階リカバリ：Router KD ＋ LoRA KD+CE）

HOPE 25% 枝刈り＋FP8 `[64, 64]` の公式 17 指標比較（平均 -6.04 pp）では、**Code `@10` (+0.7 / -1.7 pp)・IFBench (-0.9 pp)・MT (-1.5 BLEU)** がほぼ無傷である一方、**Science（GPQA @1 -17.3 pp / JGPQA -15.1 pp、ただし GPQA @4 は 70.7% まで回復）** および **Knowledge（JEMHopQA -16.0 pp）** の落ち幅が大きいことが判明した。これを受け、破滅的忘却を避けつつ効率的に精度を引き戻す **2段階回復パイプライン** を採用する。

#### Stage 1: オフライン Top-K Router KD（`arXiv:2603.02217v1` 準拠・最優先）
* **狙い**: 残存エキスパートやバックボーンを完全凍結し、**32 層のルータ（`mlp.gate`、計 7.86M パラメータ = 0.03% / 15 MB）のみ**を教師モデル（元 32B）の次トークン確率分布から Forward KL 蒸留で再校正する。
  * Fine-grained MoE（$E=128 \to 96, k=8$）のルーティング境界ズレを解消しつつ、エキスパート重みを動かさないため **Harmony 形式・Tool Calling・既存知識の忘却が原理的に起きない**。
* **蒸留ロス（Top-K + Tail KL、語彙 196k 省メモリ対応）**:
  * 既存の単層ストリーミング教師キャッシュ（`ppl_kl.py`）を拡張し、教師の Top-K（`K=64`、`int32` indices + `fp16` logprobs + `fp16` tail logprob = **386 B/token**）を事前生成して SSD に保存する（4M トークンで約 1.44 GiB、8M トークンで約 2.88 GiB）。
  * 生徒側の `log_softmax` はトークンチャンク単位（512 tok 等）で計算し、語彙サイズ `196,608` による VRAM スパイクを回避する。
  * 損失式：$\mathcal{L}_{\mathrm{RKD}} = \frac{\tau^2}{N_x}\sum_t m_{t+1} D_{\mathrm{KL}}^{\text{topK+tail}}\!\left(p_T^{(t)} \| p_S^{(t)}\right)$（既定 $\tau=1.0$、`lr=5e-5` cosine、1 epoch、`max_seq_len=2048`、`loss_mask=all`）。
* **実行環境（ローカル RTX 5090 / Colab 80 GB 両対応）**:
  * **ローカル RTX 5090（32 GB）**: 凍結バックボーンを **Block-wise FP8 `[64, 64]`（23.86 GiB）** で保持＋勾配チェックポイント有効化＋`mlp.gate` のみ BF16/FP32 学習（総 VRAM **~27 GiB** でオフロードなし完走）。学習後、更新された 32 枚の `mlp.gate.weight`（15 MB）を元の BF16 枝刈りチェックポイントへ直接差し戻すため量子化マージ誤差が発生しない。
  * **Colab A100 / H100（80 GB、`colab --auth=adc`）**: 46 GB の重み転送は行わず、**`pruning_plan.json`（15 KB）のみ転送**し、Colab 側で HF Hub から元モデルを取得→即座に 96 experts へスライス→**完全 BF16 生徒（46 GB）**のまま Router KD を実行し、学習済み `mlp.gate`（15 MB）のみ持ち帰る。
* **検証ゲート**: 完了直後に Tier 1 Held-out KL（基準値 `0.254`）と Tier 2 軽量ベンチ（1分）で即時効果判定し、改善を確認してから Stage 2 / Tier 3 へ進む。
* **HOPE 25% 実機検証結果（RTX 5090 / `fp8_b64` 凍結生徒、4M tok 1 epoch、計 ~60 分）**:
  * Tier 1 Held-out（BF16 チェックポイントへ 15 MB ルータを差し戻し評価）: Overall KL **`0.25420 → 0.22050` (-13.3%)**、Top-1 Match **`82.40% → 83.36%` (+0.96 pp)**、PPL `6.2331 → 6.0601`。全 4 カテゴリ（`coding` KL -33.8%、`agent_tool` KL -23.8%）および全 7 言語（未学習の `de/fr/ko/ru/zh` 含む）が同時改善し、忘却ゼロと FP8→BF16 ルータ転移を実証。
  * Tier 2 軽量実生成（FP8 `[64, 64]`、158 問）: Macro Avg `86.60%`（枝刈り直後 `86.67%` / 元 BF16 `86.81%`、`humaneval` `80.00% → 83.33%`、`creative_multilingual_light` `91.67% → 100.00%`）。
  * Tier 3 代表 10 タスク（FP8 `[64, 64]`、`reasoning_effort=high`、7h 12m、エラー 0）: 比較可能 9 タスク中 **7 タスク改善**（同一プロトコル 8 タスク平均 `46.53% → 47.29%` = **`+0.76 pp`**、9 タスク全体 `+0.39 pp`）。
    * `JEMHopQA (f1)`: `0.4800 → 0.5111` (**`+3.11 pp`**、公式 `0.640`)
    * `PolyMath JA high`: `0.2560 → 0.2800` (**`+2.40 pp`**、公式 `0.330`)
    * `IFBench (inst_strict / avg)`: `0.5610 / 0.5652 → 0.5640 / 0.5835` (**`+0.30 / +1.83 pp`**、公式 `0.570`)
    * `JGPQA Diamond`: `0.4293 → 0.4444` (**`+1.51 pp`**、公式 `0.580`)
    * `WMT20 EN→JA / JA→EN`: `21.34 → 22.05` (**`+0.71`**) / `18.66 → 18.76` (**`+0.10`**)
    * `Math 500`: `0.8660 → 0.8680` (**`+0.20 pp`**、公式 `0.930`)
    * `MIFEval JA (inst_strict)`: `0.7301 → 0.7080` (`-2.21 pp`)、`HumanEval+ @1`: `0.8549 (N=10) → 0.8293 (N=1)`（単発分散）、`JamC-QA (500問)`: `0.4520`（基準値取得）。
  * **結論**: 0.03%（15 MB）のルータ校正のみで論文理論値通りの回復を確認。残る専門知識・推論ギャップ（JGPQA `-13.6 pp` / JEMHopQA `-12.9 pp` / MIFEval JA `-9.2 pp`）の補完には Stage 2 LoRA（KD+CE）が必要。

#### Stage 2: Attention + 残存 Experts LoRA 回復（KL 蒸留 + CE）
* **狙い**: Stage 1 でルータ境界を整えた上で、ルータ再校正だけでは戻せない**削除エキスパート分の知識穴埋め（Science / Knowledge / Math / IF）**を行う。
* **学習対象（非対称ランク・計約 216M パラメータ / 保存アダプタ約 430 MB）**:
  * Attention（`q/k/v/o_proj`）LoRA: `r = 16, alpha = 32`（11.0M）
  * **残存 96 エキスパート（3D 融合 `gate_up_proj` / `down_proj` 専用 `LoRAQwen3MoeExperts`）**: `r = 8, alpha = 16`（196.6M）
  * Router（`mlp.gate.weight`）: Stage 1 校正済み重みから低学習率で継続微調整（`lr_router = 1e-5`、7.9M）
  * ※全 LoRA / Router 重みは FP32 マスターで更新し、BF16 計算と高精度マージ（`merge-lora`）を両立。
* **ロス関数・スケジュール**:
  * オフライン Top-64+Tail 教師キャッシュを用い、$\mathcal{L} = 0.75\,D_{\mathrm{KL}}^{\text{top64+tail}}(\tau=1.0) + 0.25\,\mathcal{L}_{\mathrm{CE}}$（`loss_mask = assistant_only`、`max_seq_len = 4096`）で忘却を抑止しつつ知識回復。
  * 学習率スケジュールは `cosine`（既定、`lr_lora = 1e-4`, `warmup = 5%`）および `wsd`（Warmup-Stable-Decay、decay 直前チェックポイント保存対応）の両対応。
* **実行環境・CLI**:
  * **Colab G4 (96 GB) / A100-H100 (80 GB)（最推奨・G4 最強コスパ）**: Web UI で手動確保したランタイムへ `plan.json` (59 KB) ＋ Stage 1 `routers.safetensors` (16 MB) ＋ `recovery_llmjp41_20m.parquet` のみ転送し、`scripts/colab_stage2_lora.py` で実行。`load_bf16_qwen3_moe_direct`（`meta` 初期化＋`SafetensorsReader` 直接 GPU ロード、ピーク CPU RAM < 2 GB）で 128→96 experts スライス＋完全 BF16（ピーク VRAM **66.28 GiB / 95 GiB**）学習を行い、アダプタ（397 MB）＋更新ルータ（16 MB）のみ持ち帰ってローカルで `prune-lab merge-lora` → Block-wise FP8 `[64, 64]` 再量子化を行う。
  * **ローカル RTX 5090 32 GB（代替）**: `student_mode: fp8_b64` で FP8 `[64, 64]` 凍結ベース + LoRA にも対応。
* **Stage 2 v1 実機検証結果（HOPE 25%、20M tok、`max_seq_len=4096`、`truncate`、Colab G4 計 ~4h 42m / ~53.5 CU）**:
  * **Tier 1 Held-out（BF16）**: Overall KL **`0.25420 → 0.22050 → 0.20777` (-18.3%)**、Top-1 **`82.40% → 83.36% → 83.79%` (+1.39 pp)**、PPL `6.2331 → 5.8789`。未学習 5 言語（`de/fr/ko/ru/zh`）も全言語で Stage 1 からさらに `+1.0〜+1.5 pp` 改善（忘却ゼロ）。
  * **Tier 2 軽量実生成（FP8 `[64, 64]`）**: `tool_call_light` **`100.00%`**（16/16）、`mgsm_ja` **`90.00%`**（元モデル超え）、`jcommonsenseqa` `96.67%`。
  * **Tier 3 代表 10 タスク（FP8 `[64, 64]`、`reasoning_effort=high`、7h 10m、エラー 0）**:
    * **大幅回復（6 タスク）**: `IFBench` **`0.5901`** (`+2.91 pp`、**公式 0.570 超え**)、`MIFEval JA` **`0.7434`** (`+3.54 pp` vs S1)、`JEMHopQA (f1)` **`0.5236`** (`+4.36 pp` vs Pre)、`JamC-QA (500問)` **`0.4760`** (`+2.40 pp` vs S1)、`WMT20 EN→JA / JA→EN` **`22.36` / `19.41`**（公式 `23.0 / 20.0` 肉薄）。
    * **長考タスクの後退原因を特定**: `JGPQA` `0.4192` (-2.52 pp)、`Math 500` `0.8440` (-2.40 pp)、`PolyMath JA high` `0.2480` (-3.20 pp)、`HumanEval+ @1` `0.8171` (-1.22 pp) は、`prepare-data` の 4,096 末尾切断（Math 37% / Code 82% / Science 18% が `<|channel|>analysis` 途中で切断・EOS 欠損）により推論時の 32k 空回答率が `+2.4〜+5.6 pp` 増加したことが直接原因と仮説立て。
* **Stage 2 v2 実機検証結果（HOPE 25%、20M tok、`max_seq_len=8192`、`truncation_policy=drop`、`include_assistant_control_tokens=true`、`ce_alpha=0.15`、`lr_lora=8e-5`、Colab G4 6h 44m / ピーク VRAM 66.53 GiB）**:
  * **Tier 1 Held-out（BF16）**: Overall PPL **`5.8167`**（Orig `6.2806` より `-0.4639` 低い）、KL **`0.21081`**（v1 `0.20777` から悪化）、Top-1 `83.75%`。
  * **Tier 2 軽量実生成（FP8 `[64, 64]`）**: Macro Avg **`87.64%`**（短〜中文では全モデル最高：`mmmlu_ja` `62.50%`、`tool_call_light` `100.00%`、`creative_multilingual_light` `100.00%`）。
  * **Tier 3 代表 10 タスク（FP8 `[64, 64]`、`reasoning_effort=high`、7h 21m、エラー 0）**: **短文改善・長文崩壊の極端な二極化**が発生し、7精度タスク平均は `58.49%`（Pre-RKD `59.68%` / Stage 1 `60.07%` / Stage 2 v1 `59.79%` を下回った）。
    * 改善（短〜中文）: `JEMHopQA (f1)` **`0.5756`**（+6.45 pp vs S1、空回答 0%）、`Math 500` `0.8680`（v1 から +2.40 pp 回復）、`HumanEval+ @1` **`0.8354`**（+0.61 pp vs S1）。
    * 大幅悪化（長文推論）: `PolyMath JA high` **`0.1680`**（-11.20 pp vs S1、空回答率 `43.2% → 56.8%`、非空正答率 `49.3% → 38.9%`）、`JGPQA Diamond` **`0.3737`**（-7.07 pp vs S1、空回答率 `13.1% → 21.7%`、非空正答率 `51.2% → 47.7%`）、`IFBench` `0.5523`（-3.78 pp vs v1）、`MIFEval JA` `0.7212`、`JamC-QA` `0.4560`、`WMT20` `22.06 / 18.90`。

### 7.5 実験総括と今後の MoE 枝刈り・回復学習の知見（`llm-jp-4.1-32b-a3b-thinking` 25% 枝刈り）

#### 5モデル横断ベンチマーク総括（Tier 3 代表 10 タスク / FP8 `[64, 64]`, `reasoning_effort=high`）
| Task | Metric | Official (BF16) | Pre-RKD (25%) | **Stage 1 RKD (採用)** | Stage 2 v1 | Stage 2 v2 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `JEMHopQA` | `f1_score` | 0.6400 | 0.4800 | **0.5111** | 0.5236 | 0.5756 |
| `JGPQA Diamond` | `extractive_match` | 0.5800 | 0.4293 | **0.4444** | 0.4192 | 0.3737 |
| `MIFEval JA` | `inst_level_strict_acc` | 0.8000 | 0.7301 | **0.7080** | 0.7434 | 0.7212 |
| `IFBench` | `inst_level_strict_acc` | 0.5700 | 0.5610 | **0.5640** | 0.5901 | 0.5523 |
| `Math 500` | `extractive_match` | 0.9300 | 0.8660 | **0.8680** | 0.8440 | 0.8680 |
| `PolyMath JA high` | `extractive_match` | 0.3300 | 0.2560 | **0.2800** | 0.2480 | 0.1680 |
| `HumanEval+ @1` | `pass@1` | 0.9000 | 0.8549 *(N=10)* | **0.8293** *(N=1)* | 0.8171 *(N=1)* | 0.8354 *(N=1)* |
| `JamC-QA (500問)` | `extractive_match` | - | - | **0.4520** | 0.4760 | 0.4560 |
| `WMT20 EN→JA` | `bleu` | 23.00 | 21.34 | **22.05** | 22.36 | 22.06 |
| `WMT20 JA→EN` | `bleu` | 20.00 | 18.66 | **18.76** | 19.41 | 18.90 |
| **7精度タスク平均** | *(JamC-QA/WMT 除く)* | **67.86%** | **59.68%** | **60.07%** | 59.79% | 58.49% |
| **WMT20 平均** | `bleu` | **21.50** | **20.00** | **20.41** | 20.88 | 20.48 |

#### 今回の実験で得られた 5 つの主要知見（他モデルへ展開する際の指針）
1. **HOPE 25% 枝刈り＋Stage 1 Router KD（純粋 KL・0.03% パラメータ）が最もコスパ・安定性が高い**
   * 単一 RTX 5090 で約 60 分（teacher cache 13 分＋Router KD 47 分）で完了し、全 7 言語・全 4 カテゴリで忘却ゼロ、Tier 3 でも 7 精度タスク平均最良（`60.07%`）・長文推論の崩壊ゼロを達成。配布ベースラインとして **Stage 1 RKD マージ済みモデル** を採用。
2. **無傷な Self-Attention への LoRA 適用は長文（>8k→32k）推論とチャンネル切替を壊す**
   * HOPE が削ったのは MoE Experts のみで Self-Attention（RoPE 外挿・Harmony 制御）は無傷だった。ここに `≤4096` / `≤8192` の学習長で Attention LoRA（`r=16`）を当てた結果、v2 実機プローブでは **23,703 トークン時点で最終回答を書き切ったのに `<|channel|>final` を出し忘れて `content=""` になる現象（`jgpqa idx=17`）** や、**31k トークンでの反復崩壊（`jgpqa idx=8`）** が発生した。
   * さらに `truncation_policy: drop`（8,192 超を除外）＋ `include_assistant_control_tokens: true` は「8k 未満の易しい問題だけでチャンネル切替・EOS を学習する生存バイアス」を生み、長文難問での位置外挿劣化を増幅した。
   * **次モデルへの教訓**: Stage 2 を行う場合は **Self-Attention を完全凍結（`attn_lora_r = 0`）し、欠損した Experts＋Router のみ学習する**こと。
3. **Post-DPO モデルに対する Pre-DPO SFT データでの CE ロス（`ce_alpha > 0`）は分布を逆行させる**
   * `llm-jp-4.1-32b-a3b-thinking` は SFT 後に **DPO** でアラインされたモデルである。一方、回復に用いた `llm-jp-4.1-thinking-sft-data` は DPO 前の SFT データであるため、`ce_alpha > 0` を混ぜると教師（Post-DPO）を模倣する代わりに Pre-DPO SFT 分布へ引き戻される（実際、Tier 1 Held-out で v2 は教師 PPL `6.2806` を大きく下回る `5.8167` まで過適合した一方、教師との KL は悪化した）。
   * **次モデルへの教訓**: 事後学習済み（DPO/RL）モデルの回復蒸留では、オフポリシー SFT ラベルへの CE を切り **純粋 Forward KL（`ce_alpha = 0.0`）** を基本とすること。
4. **長さグルーピング下のマイクロバッチ平均は短文サンプルを過重み付けする**
   * マイクロバッチ単位でトークン平均を取って `grad_accum_steps` で割る実装では、ステップ総トークン数が `4k〜56k` と 13 倍以上変動するため、短文 QA（`jaster`/`wiki`）の 1 トークン当たり勾配重みが長文理数 CoT の約 10 倍になる。次回実装時は `grad_accum_steps` 全体の総有効トークン数で正規化する。
5. **軽量ベンチ（Tier 1 / Tier 2）だけでは長文推論崩壊を見抜けない**
   * Stage 2 v2 は Tier 1 PPL（`5.8167`）・Tier 2 Macro Avg（`87.64%`、元 BF16 超え）ともに過去最高だったが、Tier 3 の 15k〜32k 長文タスク（`PolyMath JA high`, `JGPQA`）で大きく崩れた。Thinking モデルの最終判定には長文生成を含む Tier 3（特に空回答率と非空正答率の分解）が必須。

#### 回復学習用データ構成（On-distribution・弱点補強＋忘却防止型）
`llm-jp/llm-jp-4.1-thinking-sft-data` の公式サブセット（全サブセットで `reasoning_low` / `reasoning_medium` / `reasoning_high` 完備）を主軸とし、Harmony 形式・`reasoning_effort` 制御・Tool Calling を 100% 維持しながら落ち幅の大きい領域を重点配分する（Stage 1: **4M トークン / `seq=2048`**、Stage 2: **20M トークン / `seq=4096`**、1 epoch）。

| ドメイン | Stage 2 比率 (20M) | 公式サブセット（`llm-jp/llm-jp-4.1-thinking-sft-data`） | 主な回復ターゲット |
| :--- | :---: | :--- | :--- |
| **Science / STEM** | 25% (5.0M) | `nemotron3_sft_science_vendor`, `nemotron_post_v2_stem` | GPQA @1, JGPQA (-13.6 pp) |
| **日本語 Knowledge & QA** | 20% (4.0M) | `llmjp_extraction_wiki_ja_v0.3`, `jaster_v1.4.1`, `llmjp_magpie_sft_v1.0` | JEMHopQA (-12.9 pp), JamC-QA |
| **Math** | 20% (4.0M) | `nemotron_post_v3_math`, `nemotron3_sft_multilingual_v2_math_ja_stackoverflow` | Math 500 (-6.2 pp), PolyMath JA (-5.0 pp) |
| **Instruction Following** | 15% (3.0M) | `nemotron_post_v3_if` | MIFEval JA (-9.2 pp), IFBench |
| **Code** | 10% (2.0M) | `synthetic_jp_en_coding`, `logical_math_coding_wizard8x22b` | HumanEval+ / JHumanEval |
| **Agent / Chat 保護** | 10% (2.0M) | `nemotron_agentic_mix_v0.1.1_ja`, `nemotron_post_v3_chat` | Tool Call・Harmony 忘却防止 |

※Reasoning split は `low 20% / medium 40% / high 40%` で混合し、全 `reasoning_effort` 帯のルーティングと出力分布を均等に校正する。

---

## 8. 実装ロードマップ

* **Phase 1: プロジェクト基盤 & 校正データパイプライン**
  * `uv` による `pyproject.toml` 構築（RTX 5090 向け PyTorch / CUDA 12.8+ 確認）。
  * `prepare-data` の実装（`streaming=True`、公開データセット実スキーマ検証、Harmony / `<think>` / `raw_text` 正規化と `assistant_mask` 生成）。
* **Phase 2: ストリーミング基盤 & `Qwen3MoeAdapter` & HOPE コア**
  * `SafetensorsReader` / `ActivationStore`（RAM & `memmap`）/ `Qwen3MoeAdapter`。
  * HOPE 共起行列 `float64` 集計、QP ソルバ、Super Experts 検出（軽量事前プロファイル含む）。
  * `sequential`（2パス）と `cached`（1パス統計キャッシュ分離）の両ランナー＋層単位 `--resume`。
* **Phase 3: CLI・レポート・自動テスト整備**
  * 全サブコマンド（`prepare-data` / `calibrate` / `solve` / `run` / `inspect` / `verify`）の統合。
  * 合成ミニ `qwen3_moe` によるゼロ枝刈り一致テスト等の自動テスト完走。
* **Phase 4: `llm-jp-4.1-32b-a3b-thinking` 実機枝刈り & 推論検証**
  * 400万トークン校正データの生成 → `cached` で 25% / 37.5% / 50% の傾向分析 → 本番 `sequential` 実行。
  * `llama.cpp`（GGUF + imatrix 量子化）および `vLLM` での実動作・品質比較。
* **Phase 5: 拡張（必要に応じ順次）**
  * 追加 `ModelAdapter`（DeepSeek-V2/V3 系、Mixtral、GLM-4 MoE 等）。
  * 精度回復が必要な場合の軽量 `layerwise_healing` 追加。
  * 推論エンジン改造向けの非均一スケジュール、`Keep-Scale` / `Tilted Novice` 置換モード対応。
