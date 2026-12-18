# MoE エキスパート枝刈り・軽量化パイプライン 実装指示書（Agent Spec）

本ドキュメントは、単一GPU（省VRAM環境）において大規模 MoE（Mixture-of-Experts）LLM の低活性・冗長エキスパートを自前実装で枝刈り（Pruning）し、回復学習および量子化まで一貫して実行するパイプラインの設計仕様書です。実装担当エージェントは、各セクションの数式・制約・参照論文リンク（HTML版は直接Web取得可能）を確認のうえ実装を進めてください。

## 1. ターゲット設定（実行前パラメータ）

実装時は以下の設定値をコンフィグ（YAML / CLI引数）として外部化してください。未指定箇所はプレースホルダとしています。

| パラメータ | 設定値 / プレースホルダ | 説明 |
| :--- | :--- | :--- |
| `target_model_id` | `[TARGET_MODEL_ID]` | Hugging Face モデルID またはローカル `safetensors` パス |
| `target_prune_ratio` | `[TARGET_PRUNE_RATIO]` | 全MoE層平均のエキスパート削減率（目安：`0.25` 〜 `0.40`、最大 `0.50`） |
| `vram_budget_gb` | `[VRAM_BUDGET_GB]` | 単一GPUの利用可能VRAM上限（BF16モデル全体は載らない前提） |
| `replacement_mode` | `trained_scale_reroute` または `tilted_novice` | 削除スロットの処理方式（両対応しフラグで切替可能にすること） |
| `recovery_mode` | `none` / `layerwise_healing` / `router_kd` | 枝刈り後の精度回復ステップ |
| `quant_format` | `w4a16_gptq`（任意で切替可） | 最終段の重み量子化方式（必ず枝刈り・回復の後に実行） |

**維持すべきターゲット能力・言語プロファイル**
- **主要言語**: 日本語・英語（双方向で自然な生成・推論を維持）
- **副次言語**: その他主要言語（中国語・韓国語・欧州主要言語など）の文字化け・英語暴走を起こさない最低限の維持
- **重点能力**: ① 汎用エージェント能力（マルチターンTool Use / JSON出力 / 長文脈状態追跡）、② コーディング、③ クリエイティブライティング（特に日本語の文体・比喩・対話表現）

## 2. パイプライン全体の実行順序（厳守）

処理順序は必ず以下の**一方向**で実装してください。順序を入れ替えるとルーティング分布とヘッセ行列の前提が崩れます。

1. **BF16 層順次（Layer-by-Layer）校正・枝刈り**（必要に応じて `Tilted Novice` の閉形式フィット、または層内局所回復を同一ループ内で実行）
2. **枝刈り後の回復学習（任意：`Router KD` または生存エキスパートへの軽量 `LoRA`）**
3. **重み量子化（`GPTQ` / `AWQ` 等の PTQ）**
   - **理由**: GPTQ/AWQ のヘッセ行列 $H = X X^\top$ やスケーリング係数は「枝刈り後に実際に各生存エキスパートへ到達するトークン分布」で計算する必要があるため。また、重要度スコア算出自体も疑似量子化状態より元の BF16 で行う方が高精度であることが確認されています（MoE-XBench, 2026）。

## 3. 省VRAM・層順次ストリーミング基盤（Layer-by-Layer Streaming）

BF16 の全重みを一度に VRAM や CPU RAM に展開してはいけません。また、Hugging Face の `device_map="auto"` でバッチごとに重みをオフロードする実装は、PCIe 転送がバッチ数回発生するため**使用禁止**とします。

### 実装アーキテクチャ
- **ループ構造の逆転**: **外側ループをレイヤー $l \in \{0, \dots, L-1\}$、内側ループを校正ミニバッチ $b$** とし、各層の重みロードを全工程で1回（または2パスでもVRAM保持のまま1回ロード）に抑えます。
- **単層遅延ロード**: `safetensors.safe_open` と `model.safetensors.index.json` を用い、`meta` デバイスで構築した単層モジュールに対して `model.layers.{l}.*` のテンソルのみを直接 GPU（BF16）へロードします。
- **隠れ状態バッファ $H$ の管理**:
  - 最初に `embed_tokens` のみを GPU に載せ、全校正系列の初期隠れ状態 $H \in \mathbb{R}^{N_{\text{seq}} \times S \times d}$（BF16）を作成して CPU Pinned Memory、またはホスト RAM が不足する場合は NVMe SSD 上の `numpy.memmap` に配置します（200万トークン・$d=4096$ でも約 16.4 GB）。
  - 生成ではなく一括 Prefill のため **KVキャッシュの保持は不要**です。
- **2パス層順次伝播（推奨）**:
  - **パス1（統計収集）**: 第 $l$ 層に $H$ をミニバッチ単位で通し、重要度統計（共起行列 $F$・最大活性値・必要に応じ共分散統計）を GPU 上でストリーミング加算します。
  - **枝刈り実行**: 層内の削除エキスパート集合 $P_l$ を決定し、層構造を更新します。
  - **パス2（次層入力の更新）**: **枝刈り後**の第 $l$ 層に再度 $H$ を通して出力を計算し、CPU / `memmap` 上の $H$ をインプレース上書きして第 $l+1$ 層への入力とします（前層の枝刈り誤差を次層の統計と量子化に反映させるため）。
  - 縮小済みの第 $l$ 層を出力用 `safetensors` に書き出し、`del layer` と `torch.cuda.empty_cache()` で VRAM を解放します。
- **Expert Chunking フォールバック（超大規模モデル対応）**:
  - 1層分の全エキスパートすら VRAM に収まらない場合は、Attention と Router のみを先に実行してトークンごとの選択エキスパートIDとゲート重みを確定させた後、エキスパートをチャンク（例：32個単位）で GPU にストリーミングして該当トークンのみ計算してください。

## 4. 校正データセット仕様とトークン集計マスク

### トークン予算と配分比率
- **総トークン予算**: **200万〜400万トークン**（例：`2,048`〜`4,096` トークン × `500`〜`1,000` 系列）。
- **カウント基準**: 日本語や他言語は英語の 1.5〜2倍以上のトークンを消費するため、サンプル件数ではなく**必ずトークナイズ後のトークン数ベース**で以下の比率に合わせてください。
- **言語比率目安**: **日本語 40〜45% / 英語 40〜45% / その他主要6〜8言語（中・韓・独・仏・西・露など） 10〜15%**。

| ドメイン枠 | トークン比率 | 言語内訳目安 | データ形式・構成要件 |
| :--- | :--- | :--- | :--- |
| **汎用エージェント・Tool Use** | 25〜30% | 日 12% / 英 15% | マルチターンの Function Calling、JSON 出力、ツール実行結果の観察と計画修正を含む軌道（SWE-Bench 軌道、ツール利用対話など） |
| **コーディング** | 25% | 日 5% / 英 20% | 複数言語のソースコード、デバッグ・実装解説対話（Evol-CodeAlpaca 相当など） |
| **クリエイティブライティング** | 25% | 日 18% / 英 7% | 小説、情景描写、脚本、キャラクター対話、エッセイ（日本語の文体・語尾・比喩表現を保護するため日本語比率を厚くする） |
| **汎用知識・多言語ベース** | 20〜25% | 日 7% / 英 3% / 他言語 12% | Wikipedia 多言語版、多様な Web 文書、数学・論理推論少々（他言語のスコア0即死を防ぐ枠） |

### チャットテンプレートとプレフィックス除外マスク（重要）
- Instruct モデルや Thinking 対応モデルでは、実運用と同一のチャットテンプレート（Thinking を使用するなら思考ブロック込み、不使用なら空タグで無効化した形式）で系列を整形してフォワードパスに通してください。
- **集計マスク（`assistant_mask`）**: システムプロンプトや `<|im_start|>assistant` 等の定型プレフィックスは全サンプルに出現するため、無差別に集計すると定型タグ処理エキスパートばかりが高スコアになります。**フォワード計算自体は全トークンで行いつつ、重要度スコア（$F$ 行列等）の加算対象は「アシスタント応答本文およびツール呼び出し部分」のトークン位置のみに限定**してください。

## 5. エキスパート選択アルゴリズム（HOPE）と必須保護ガード

### 第1選択：`HOPE`（2次共起相互作用に基づく2次計画法）
1次手法（独立スコアリング）では高圧縮時にエキスパート間の協調クラスタが壊れるため、共起相互作用行列 $F \in \mathbb{R}^{E \times E}$ を `float64` で集計する **HOPE**（Tseng et al., 2026）を標準採用します。

各 MoE 層（ルーティング対象エキスパート数 $E$）において、対象マスク内のトークン $x$ で活性化された Top-$k$ 集合を $T(x)$、ゲート重みを $g_i(x)$、エキスパート出力の L2 ノルムを $\|f_i(x)\|_2$ とすると、$F$ の各要素は次式で定義されます。

$$F_{i,j} = \frac{1}{|\mathcal{X}_{i,j}|} \sum_{x \in \mathcal{X}_{i,j}} g_i(x) g_j(x) \|f_i(x)\|_2 \|f_j(x)\|_2, \qquad \mathcal{X}_{i,j} = \{x : i, j \in T(x)\}$$

（一度も共起しないペア $|\mathcal{X}_{i,j}| = 0$ は $F_{i,j} = 0$ とします。対角成分 $F_{i,i}$ は実質的に REAP スコアに対応します。）

この層で削除するエキスパート数を $|P_l|$ とするとき、削除インジケータ $p \in \{0, 1\}^E$（$p_k = 1$ が削除、$0$ が保持）に関する以下の2次計画問題（QP）を連続緩和（$p \in [0, 1]^E$）＋標準ソルバ（射影勾配法や SciPy / OSQP 等）で解き、上位 $|P_l|$ 個を丸めて削除集合を決定します。

$$P_l^* = \arg\min_{p \in \{0,1\}^E} \; p^\top F p \quad \text{s.t.} \quad \sum_{k=1}^E p_k = |P_l|, \quad p_s = 0 \; (\forall s \in \mathcal{S}_{\text{protected}})$$

*(備考: 軽量な1次ベースラインも比較用に残す場合は、統一スコア族 $S_j(b, \alpha, \beta) = \frac{1}{N_j^b}\sum_{t} \mathbf{1}[j \in \mathcal{E}_t] g_{j,t}^\alpha \|f_{j,t}\|_2^\beta$ を実装し、`REAP` $=(1,1,1)$、`SGE` $=(0,2,2)$、汎用コーパス単独時の `MAN` $=(1,0,1)$ を引数で切り替えられるようにしてください。)*

### 必ず実装すべき3つの保護ガード
1. **Shared Experts / Dense 層の除外**: 常時発火する共有エキスパート（Shared Experts）および通常の Dense MLP 層は絶対に枝刈り対象に含めないでください。
2. **Super Experts（巨大活性エキスパート）の自動保護**: DeepSeek 系などのモデルには、通常の100倍〜1000倍超の巨大な出力要素（Massive Activations）を出して表現空間を支える Super Experts が全層中1〜2個存在し、1個消すだけでモデル全体が崩壊します。校正パス中に各エキスパートの要素最大絶対値 $m_j = \max_{x, c} |f_{j,c}(x)|$ を記録し、層内中央値に対して極端な外れ値（または Su et al., 2026 の基準）を示すエキスパートは保護集合 $\mathcal{S}_{\text{protected}}$（$p_s = 0$ 固定）に入れてください。
3. **入出力層の削減率緩和（非均一層別スケジュール）**: 多言語処理と日本語の文体・語彙生成は**最初の10〜15%の層と最後の10〜15%の層**の少数エキスパートに強く集中し、中間層（35〜65%）は言語間で広く共有されます。平均削減率 `target_prune_ratio` を維持しつつ、**最初と最後の約15%の MoE 層は削減率を半分程度に抑え、中間層に削減予算を振り分ける台形スケジュール**（または GRAPE の層内類似度＋層間エントロピー制約による大域配分）を実装してください。

## 6. 削除後のルーティング規約とスロット置換（重要）

エキスパート削除後の挙動として、以下の2モードを実装してください。

### モードA：追加パラメータ0の再ルーティング（`Trained-Scale Rule` の厳守）
対象モデルのルーター実装コードを確認し、**学習時に Top-$k$ 選択後のゲート再正規化（合計1への正規化）を行っていたかどうか**で処理を分岐させてください（Ali et al., 2026）。ここを誤ると選択アルゴリズムの差以上に精度が劣化します（最大 8.5 ポイント差）。

- **パターン1：Top-$k$ 再正規化「なし」で学習されたルーター（OLMoE, DeepSeek-V2-Lite 等）→ `Keep-Scale Rerouting`**
  - 削除したエキスパートの重み本体（FFN）は削除しますが、**ルーター射影行列 $W_r \in \mathbb{R}^{E \times d}$ には全 $E$ 個分の行を残します**。
  - 推論時はまず全 $E$ 行で元の Softmax 確率 $p_e$ を計算し、その後で削除済みインデックスのスコアを $-\infty$ にマスクして生存エキスパートから Top-$k$ 集合 $S$ を選び、**ゲート重みとしては再正規化せず元の $p_j$ ($j \in S$) をそのまま使用**します（削除行を消して Softmax を取り直すと生存ゲートが $1/(1 - P_{\text{pruned}})$ 倍に膨張して残差バランスが壊れるため）。
- **パターン2：Top-$k$ 再正規化「あり」で学習されたルーター（Qwen3, GLM-4.5, Mixtral, Moonlight, Granite 等）→ `Renormalized Rerouting`**
  - ルーター行列 $W_r$（およびバイアスがある場合は対応要素）から削除エキスパートの行を物理的にスライス除去し、残ったエキスパート集合から選んだ Top-$k$ の中で学習時と同じ正規化（$g_j = c \, p_j / \sum_{e \in S} p_e$）を行います。

### モードB：高圧縮・量子化併用向けの軽量近似置換（`Tilted Novice`）
40〜50%以上の高圧縮時や後段で 4bit/3bit 量子化を行う場合に有効な選択肢として、ルーターは一切変更せず、削除されたエキスパート $i$ のスロットを低ランク線形写像で置換する **Tilted Novice**（Ali et al., 2026）を選択可能にしてください。

$$N_i(x) = \mu_i + U_i \operatorname{clip}(V_i x - \bar{\phi}_i, \; \pm c_i)$$

- **閉形式フィッティング手順（勾配学習不要）**:
  1. エキスパート $i$ にルーティングされた校正トークン集合 $\Omega_i$ 上で、`float64` にてトークン数、入力平均 $\bar{x}_i$、出力平均 $\mu_i \in \mathbb{R}^d$、中心化共分散 $C_{xx}, C_{xy}$ をストリーミング集計します（$|\Omega_i| \le 4r$ の場合は定数 $\mu_i$ のみにフォールバック）。
  2. 相対リッジ正則化 $G = C_{xx} + \lambda \operatorname{diag}(C_{xx})$（$\lambda = 10^{-2}$）の Cholesky 分解 $L L^\top = G$ とフルランク解 $A = G^{-1} C_{xy}$ を計算します。
  3. $L^\top A$ を SVD（$Q \Sigma W^\top$）し、上位ランク $r$（デフォルト $r = 32$、省メモリなら $r = 8$）を取って $V_i = \Sigma_r Q_r^\top L^{-1} \in \mathbb{R}^{r \times d}$、$U_i = W_r \in \mathbb{R}^{d \times r}$ とします。
  4. 射影特徴平均 $\bar{\phi}_i = V_i \bar{x}_i \in \mathbb{R}^r$ を畳み込み（$\bar{x}_i$ 自体の保存は不要）、クリッピング閾値 $c_i \in \mathbb{R}^r$ を射影特徴の標準偏差の $4\sigma$ に設定します（追加パラメータは削除1個あたり $d + 2rd + 2r$ のみ）。
  5. 後段で重み量子化を行う際も、この `Tilted Novice` モジュールとルーター重みは **BF16/FP16 のまま非量子化で保持**してください。

## 7. 枝刈り後の回復学習（Recovery）と量子化（PTQ）

### 回復学習オプション（省VRAM対応）
- **オプション1：単層ループ内の局所回復（`layerwise_healing`）**
  - セクション3の単層ループ内（パス1とパス2の間）にて、枝刈り前の元レイヤー出力 $Y_{\text{orig}}^{(l)}$ を教師とし、生存エキスパートを凍結したままその層のルーター（または軽量アダプタ）のみを数エポック MSE 最小化で更新します。常に1層分の VRAM（2〜5 GB）で完結します。
- **オプション2：エンドツーエンドのルーター知識蒸留（`Router KD`, Hyeon & Do, 2026）**
  - 未枝刈りモデルの最終ロジット（Top-128 logprobs 等）を事前キャッシュしておき、枝刈り後モデルのエキスパート・Attention をすべて凍結（VRAM不足時は NF4 / INT8 でロード可）し、**全層のルーター重みのみを BF16 で学習可能**にして KL ダイバージェンスで蒸留します。
  - **注意**: 枝刈り後の回復学習（Router KD や生存エキスパートへの LoRA）では、**補助負荷分散損失（Auxiliary Load-Balancing Loss, $L_{\text{aux}}$）は必ず無効化（係数 0）**してください。有効のままにすると専門化したルーティングが強制分散され精度が低下します。

### 最終段の重み量子化（GPTQ / AWQ）
- 枝刈り（および回復学習）が完了したチェックポイントに対し、同じく層順次ストリーミングで 4bit（W4A16 等）の GPTQ または AWQ を適用します。
- 各エキスパートのヘッセ行列は、**枝刈り後のルーティングで実際にそのエキスパートへ到達したトークン活性**から集計してください（到達トークン数が極端に少ない線形層は RTN フォールバックを入れて数値破綻を防ぐこと）。
- Attention 層および Shared Experts は最低 4bit 以上を維持し、ルーターおよび `Tilted Novice` は 16bit（BF16/FP16）のまま保持します。

## 8. 実装検証・テストチェックリスト

エージェントは実装完了時に以下の検証を自動テストまたはスモークテストで確認してください。

- [ ] **ゼロ枝刈り一致テスト**: `target_prune_ratio = 0.0` でパイプラインを通した際、元の未枝刈りモデルと出力ロジットがビット単位（または浮動小数点誤差 $10^{-6}$ 以内）で一致すること。
- [ ] **ルーティング到達ゼロ確認**: 再ルーティングモードにおいて、削除されたエキスパートへの到達トークン数が全層で厳密に `0` であること、かつ `Keep-Scale` 対象モデルでゲート重みの和が不要に 1 へ正規化されていないこと。
- [ ] **多面的生成スモークテスト**: 多肢選択（MMLU等）のスコアは生成崩壊を隠すため、必ず ① Python 等のコード生成（構文エラーが出ないか）、② マルチターン JSON Tool Call、③ 日本語の創作長文生成（語尾ループや英語への勝手な切り替わりがないか）、④ 副次言語（中・韓・欧州言語の短文翻訳/応答で UTF-8 文字化けがないか）を実生成で確認すること。

## 9. 参照論文・参考実装リンク集（エージェント参照用）

実装の詳細な数式導出や境界条件を確認する場合は、以下の論文（特に直接テキスト取得しやすい `arxiv.org/html/` リンク）および公式リポジトリを参照してください。

| トピック / 手法名 | 論文タイトル・著者 | 参照リンク（HTML / PDF / Code） |
| :--- | :--- | :--- |
| **HOPE**（2次相互作用QP枝刈り） | *Higher-order pruning of experts in mixture-of-experts language models* (Tseng et al., 2026) | [arXiv Abs](https://arxiv.org/abs/2609.18916) / [arXiv HTML](https://arxiv.org/html/2609.18916v2) / [解説Blog](https://huggingface.co/blog/amazon/higher-order-pruning-experts) / [GitHub (awslabs/HOPE)](https://github.com/awslabs/HOPE) |
| **Trained-Scale Rule & Tilted Novice** | *What We Keep of What We Forget: Replacement Operators and Routing Semantics in Training-Free MoE Expert Pruning* (Ali et al., 2026) | [arXiv HTML](https://arxiv.org/html/2610.41366v1) / [arXiv PDF](https://arxiv.org/pdf/2610.41366) |
| **統一1次スコア族**（MAN / MSAN / SGE） | *How to Score Experts for One-Shot MoE Expert Pruning: A Unified Formulation and Selection Principle* (Liu et al., EMNLP 2026) | [arXiv HTML](https://arxiv.org/html/2606.15716v1) / [ACL PDF](https://aclanthology.org/2026.findings-emnlp.941.pdf) / [GitHub](https://github.com/ZongfangLiu/unified-expert-pruning) |
| **REAP**（1次ルーター重み×活性ノルム） | *REAP the Experts: Why Pruning Prevails for One-Shot MoE Compression* (Lasby et al., ICLR 2026) | [arXiv HTML](https://arxiv.org/html/2510.13999v3) / [llm-compressor Docs](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/reap_expert_pruning/) |
| **Router KD**（枝刈り後のルーター知識蒸留） | *Is Retraining-Free Enough? The Necessity of Router Calibration for Efficient MoE Compression* (Hyeon & Do, 2026) | [arXiv Abs](https://arxiv.org/abs/2603.02217) / [arXiv PDF](https://arxiv.org/pdf/2603.02217) |
| **Super Experts 検出と保護** | *Unveiling Super Experts in Mixture-of-Experts Large Language Models* (Su et al., ICLR 2026) | [arXiv Abs](https://arxiv.org/abs/2507.23279) / [arXiv HTML](https://arxiv.org/html/2507.23279v1) / [GitHub](https://github.com/ZunhaiSu/Super-Experts) |
| **GRAPE**（層間非均一予算配分） | *Does a Global Perspective Help Prune Sparse MoEs Elegantly?* (Zhang et al., 2026) | [arXiv HTML](https://arxiv.org/html/2604.06542v1) |
| **多言語ルーティング分岐・プレフィックス罠** | *English Calibration Erodes Lithuanian in Expert-Pruned Mixture-of-Experts Language Models* (Rasymas & Kvedaras, 2026) | [arXiv HTML](https://arxiv.org/html/2611.07654v2) |
| **校正データ規模・多様性の検証** | *Towards Robust Calibration Dataset for Domain-General Mixture of Experts Pruning* (Salim et al., 2026) | [arXiv HTML](https://arxiv.org/html/2610.15578v1) |
| **MoE-XBench**（BF16枝刈り→量子化の順序検証） | *Benchmarking Composable Compression Techniques in Mixture-of-Experts LLMs* (Benazir et al., 2026) | [arXiv HTML](https://arxiv.org/html/2608.21693v1) |
