# FCGrad with independent local IPPO agents

原論文の Algorithm 1、§3.3、Appendix C.3 に基づく独立した実装です。
既存の `IPPO/`、`FCGrad/`、`GradientIntegration/` の学習コードと設定を変更しません。
環境は7体の `harvest_common_open` と `clean_up` に対応しています。
Clean Upは修正版の局所観測 `observation_version=corrected` を使います。

## 構成と論文との対応

- 各エージェントは独立したパラメータ、勾配クリップ、Adam状態を持ちます。
  パラメータの先頭のID軸に `vmap` を適用し、エージェント間の平均・総和はしません。
- 各ネットワークの入力は、そのエージェント自身の局所観測だけです。
  全員の観測を連結した中央Criticはありません。
- CNNは32チャネルの5×5、3×3、3×3、ReLU、全結合64です。
  既存IPPOと同様の64ユニットのheadを使い、個人・集団の価値headを分離しています。
  各エージェント内ではActorと2つのCriticがCNN encoderを共有します。
- 個人報酬は `info.original_rewards[i]`、集団報酬はその全員平均です。
  環境が返す共有報酬の総和を学習報酬としては使いません。
- 2つの価値headに対してGAEを計算し、実際の遷移の終端でbootstrapを切ります。
- 各個体の2つのPPO surrogateを微分し、Algorithm 1の射影・混合を適用します。
  分岐はその個体自身の `V_ind <= V_col` です。個人価値の全員平均とは比較しません。
- `GRADIENT_START_ENV_STEPS` で、FCGradの開始前に集団勾配のみで学習する期間を
  指定できます。射影の緩和、エージェント数による
  clip幅の除算はありません。Harvestではβ=0.8、Clean Upではβ=0.7、PPO clip=0.2です。
- 方策勾配を調整した後、entropyと2つの価値損失の勾配を一度加え、個体ごとに
  global-norm clippingとAdamを適用します。価値損失は
  `VF_COEF * sum_head(0.5 * mean(max(MSE, clipped_MSE)))` です。

論文で記載されていない部分には実装上の選択があります。優先判定は、独立した
reset streamから固定した32個の初期観測に対する2つの価値headの平均を使い、
全PPO epoch中固定します。Advantage正規化の既定値は個体・head別のミニバッチ標準化
`ADVANTAGE_NORMALIZATION=per_head` です。感度確認には `none` または
`shared_scale`（個体内の2headに共通する標準偏差で除算、中心化なし）を指定できます。
head内部の隠れ層構成、価値clip、初期状態の有限サンプル推定、正規化の詳細は
著者コードとの一致を確認できていません。論文記載の公開先には確認時点でLICENSEのみが
あり、著者実装との逐語的な一致を保証するものではありません。

## 実行

`SocialJax/` を作業ディレクトリとし、既存のSocialJax用Python環境を使います。

```bash
# Appendix C.3の収集・更新設定: 64環境 × 1000step、500minibatch × 2epoch
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m algorithms.FCGradIPPO.train --config-name harvest_fcgrad

# 既存MAE runと同じ収集・更新設定: 10環境 × 50step、4minibatch × 2epoch
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m algorithms.FCGradIPPO.train --config-name harvest_short_rollout

# Clean Up: 64環境 × 1000step、500minibatch × 2epoch
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m algorithms.FCGradIPPO.train --config-name cleanup_fcgrad

# Clean Upの短いrollout: 10環境 × 50step、4minibatch × 2epoch
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m algorithms.FCGradIPPO.train --config-name cleanup_short_rollout
```

全設定で160M環境遷移、seed 31が初期値です。原論文の設定は大きなrolloutを保持するため、
空きGPUメモリを確保して実行してください。`short_rollout` は計算条件を変えた別実験です。
W&Bは現在の設定では `online` です。無効にする場合は `WANDB_MODE=disabled` を指定します。
保存先は `runs/<ENV_NAME>/<条件>_<目的>_seed<seed>/` です。
Clean Upの設定はHarvestの学習設定を継承し、環境、観測版、β、W&Bプロジェクトを変更します。
全設定で最初の10M環境遷移は集団勾配のみを使います。
最初からFCGradを使う場合は `GRADIENT_START_ENV_STEPS=0` を指定します。
既存保存先を新しい学習で上書きしません。

## 複数seedの逐次実行

`train_seeds` を使うと、指定した順に独立した学習を実行できます。
各seedを別のPythonプロセスで起動し、学習・最終PKL保存・設定された最終評価・
W&Bの終了処理が完了してから次のseedを開始します。
seed間でパラメータ、Adam状態、環境状態、乱数状態を引き継ぎません。
学習用の `SEED` だけを変更し、`INITIAL_STATE_SEED` と `TEST_SEED` は共通の比較条件として維持します。

```bash
# SocialJax/ で実行。31 → 32 → 33 → 34の順に実行します。
python -m algorithms.FCGradIPPO.train_seeds --config-name harvest_fcgrad --seeds 31,32,33,34
python -m algorithms.FCGradIPPO.train_seeds --config-name cleanup_fcgrad --seeds 31,32,33,34
python -m algorithms.FCGradIPPO.train_seeds --config-name harvest_adaptive --seeds 31,32,33,34
python -m algorithms.FCGradIPPO.train_seeds --config-name cleanup_adaptive --seeds 31,32,33,34
```

各コマンドは指定した1手法・1シナリオのseed列を実行します。
通常の学習と同じく `runs/<ENV_NAME>/paper_<ACTOR_OBJECTIVE>_seed31/` などに
`actor.pkl` と `training_state.pkl` を保存します。その他のHydra設定も末尾に指定できます。
seed一覧は空白で区切らず、`--seeds 31,32,33,34` の形式で渡してください。

```bash
# 保存先を変える場合、${SEED}を含めてseedごとの保存先を分けます。
# シングルクォートでシェルによる${...}の展開を防ぎます。
python -m algorithms.FCGradIPPO.train_seeds --config-name cleanup_adaptive --seeds 31,32,33,34 \
  'OUTPUT_DIR=./algorithms/FCGradIPPO/runs/${ENV_NAME}/series2_${ACTOR_OBJECTIVE}_seed${SEED}' \
  WANDB_MODE=disabled
```

起動前に全seedの保存先を確認し、既存フォルダや保存先の重複があれば学習を開始せず停止します。
既に完了したseedがある場合は一覧から外すか、新しい保存先を指定してください。
途中のseedが失敗すると後続seedも停止します。Ctrl+Cでは現在のseedへ割り込みを送り、
既存の `interrupted.pkl` 保存処理を待ってから終了します。
独立した初期化を保つため、このCLIでは `RESUME` を指定できません。
途中のseedの再開には通常の `train` CLIを使い、完了後に残りのseedを実行してください。

射影と個人勾配の混合を切り分ける対照条件も、同じ学習ループで実行できます。

```bash
python -m algorithms.FCGradIPPO.train --config-name harvest_short_rollout ACTOR_OBJECTIVE=collective
python -m algorithms.FCGradIPPO.train --config-name harvest_short_rollout ACTOR_OBJECTIVE=weighted
```

`collective` は集団PPO勾配のみ、`weighted` は衝突時も `(1-β)g_ind+βg_col` です。
いずれも独立した局所Criticと同じ補助損失を維持し、目的ごとに保存先を分けます。

## IPPOベースのadaptive_revision

改訂版の適応型勾配調整を `ACTOR_OBJECTIVE=adaptive_revision` で利用できます。
各個体は独立したActor、局所Critic、Adam状態を維持します。行動前の累積個人報酬Cと
収集時の個人価値Vから、同じ環境・時刻の全員に対する
`h_i = mean(C+V) - (C_i+V_i)` を計算します。Cはrollout間で引き継ぎ、
エピソード終端でリセットします。hと保護水準rhoは収集時に固定し、PPO epoch中に更新しません。

正側は `rho=tanh(log(3)*h/(2*H+))`、負側は
`rho=tanh(log(3)*h/(2*abs(H-)))` です。設定は既存のGradientIntegration改訂版に合わせています。

| シナリオ | `ADAPTIVE_REVISION_H_POSITIVE` | `ADAPTIVE_REVISION_H_NEGATIVE` |
| --- | --- | --- |
| Harvest | 35 | -5 |
| Clean Up | 200 | -20 |

個体・head別にミニバッチのadvantageを正規化した後、各個体のサンプルを `h>0` と
`h<=0` に分けます。群ごとの個人・集団PPO勾配とrhoの平均から、個人保護の下限を
満たす最大の集団混合率betaを求めます。混合則は既存の
`GradientIntegration/gradient/adaptive_revision.py` を利用します。
群内で調整した勾配を、その個体内だけでサンプル数に比例して集約します。
個体間で勾配を平均しません。この方式では固定の `BETA` と初期状態の価値優先判定は
混合率を決めません。価値損失・entropy・勾配クリップ・Adamは集約後に適用します。

```bash
# SocialJax/ で実行。64環境 × 1000stepの設定。
python -m algorithms.FCGradIPPO.train --config-name harvest_adaptive
python -m algorithms.FCGradIPPO.train --config-name cleanup_adaptive

# 10環境 × 50stepの設定。
python -m algorithms.FCGradIPPO.train --config-name harvest_adaptive_short_rollout
python -m algorithms.FCGradIPPO.train --config-name cleanup_adaptive_short_rollout
```

学習量・seed・学習率・開始step・W&B設定は対応するFCGradIPPO設定を継承します。
既定では10M環境遷移後からadaptiveを適用し、開始前は集団勾配のみを使います。
最初から適用する場合は `GRADIENT_START_ENV_STEPS=0` を指定します。
保存先は `runs/<ENV_NAME>/paper_adaptive_revision_seed<seed>/`、短いrolloutでは
`runs/<ENV_NAME>/short_rollout_adaptive_revision_seed<seed>/` です。
評価・再開には下記と同じCLIを使えます。再開時のH+・H−や目的の変更は拒否します。

`gradient_beta_mean`、`gradient_rho_mean` は有効な群についての平均、
`gradient_collective_only_fraction` はbetaが1の群に属するサンプルの割合です。
`gradient_local_violation_fraction` は群内調整直後、
`gradient_agent_violation_fraction` は同じ個体の群を集約した後の保護制約違反率です。
`gradient_min_local_margin` と `gradient_min_agent_margin` は全個体・全更新の最小値です。
これらの診断はentropy・価値損失・Adam適用前のもので、最終報酬の下限を保証しません。
違反判定は既存ソルバーの相対許容誤差を使います。ほぼ同一直線上の勾配ペアでは、
FP32の微小な負のマージンも違反として記録されるため、違反率と最小マージンを併せて確認します。
群の平均beta・rho・違反率は個体・ミニバッチ・epoch間では等重みで平均します。
待機中はadaptive固有の勾配指標が0になり、`score_rho_mean` などの収集時指標は記録します。

MAE・MAPPOと同様に、勾配調整の開始を遅らせる場合は次のように指定します。

```bash
python -m algorithms.FCGradIPPO.train --config-name harvest_fcgrad \
  GRADIENT_START_ENV_STEPS=5000000 \
  OUTPUT_DIR=./algorithms/FCGradIPPO/runs/harvest_common_open/delay5m_fcgrad_seed31
```

`GRADIENT_START_ENV_STEPS` は0以上の整数で、省略時は0、付属設定では10Mです。
全並列環境で消費した環境遷移数（`NUM_ENVS * NUM_STEPS` / rollout）を数え、
rollout開始時点の `env_steps >= GRADIENT_START_ENV_STEPS` からFCGradを適用します。
例えば1rolloutが64,000遷移なら、5,000,000の指定は開始stepが5,056,000のrolloutから有効です。
開始前の方策勾配は集団勾配のみです。2つのCritic・entropyの更新は継続し、
切り替え時にAdam状態や学習率をリセットしません。
`weighted` も指定stepまでは集団勾配のみ、以降は固定比率の混合を使います。
`collective` は全期間で集団勾配のみです。

## 記録・再開・評価

`training.jsonl` の収益は完了エピソードだけで集計し、未完了時はnullとします。
チーム収益・平均個人収益・幾何平均・最低個人収益・Jain・Giniを記録します。
W&Bでは既存のMAE・MAPPOと同じパネルで比較できるよう、送信時に以下の名前へ変換します。
ローカルのJSONL・JSONは従来の名前を維持します。

| ローカル指標 | W&B指標 |
| --- | --- |
| `personal_team_return` | `returned_episode_returns` |
| `personal_min_return` | `train/min_return` |
| `personal_jain_given_nonzero` | `train/jain_positive_episodes` |
| `personal_gini_given_nonzero` | `train/gini_positive_episodes` |

集計は完了エピソードだけを対象とし、Jain・Giniは全員の収益が0のエピソードを除きます。
対象エピソードがない指標はW&Bに送信せず、実際に収益が0だった場合は0を送信します。
この名前変換は変更後のコードで送信するログに適用され、送信済みの履歴は変わりません。

`gradient_*_dot_direction` は補助損失・Adam前、`actual_*_dot_delta` はそれらを適用した
実際のパラメータ変位との内積です。`min_*_dot_direction` は全個体・全minibatchの最小値、
その他の勾配指標は全個体・全minibatchの平均です。`priority_*` は2つの初期価値推定値です。
`gradient_adjustment_enabled` はFCGradが実際に有効な更新で1、開始前・対照条件では0です。
`rollout_start_env_step` と併せて切り替えを確認できます。
ログ間隔にかかわらず、切り替え直前・直後のrolloutを記録します。
これらは実報酬の単調改善を保証する指標ではありません。

各checkpointには全個体のパラメータ、Adam状態、環境、乱数、エピソード途中の個人報酬和、
学習カウントを保存します。1M環境遷移の区切りを超えた最初のrolloutで保存します。
評価用の `actor.pkl` は全個体のactor-criticパラメータをまとめたpytreeです。

```bash
python -m algorithms.FCGradIPPO.train --config-name harvest_short_rollout \
  RESUME=./algorithms/FCGradIPPO/runs/harvest_common_open/short_rollout_fcgrad_seed31/checkpoints/step_1000000.pkl \
  OUTPUT_DIR=./algorithms/FCGradIPPO/runs/harvest_common_open/resumed_fcgrad_seed31

python -m algorithms.FCGradIPPO.evaluate \
  ./algorithms/FCGradIPPO/runs/harvest_common_open/short_rollout_fcgrad_seed31 --episodes 32

python -m algorithms.FCGradIPPO.evaluate \
  ./algorithms/FCGradIPPO/runs/clean_up/short_rollout_fcgrad_seed31 --episodes 32
```

学習ログにはHarvestの `AppleCount_info`、Clean Upの `clean_action_info` と
`cleaned_water` をシナリオ別に記録します。Clean Upの2指標はstep・並列環境・個体の平均で、
それぞれ清掃行動の割合と環境が返す清浄な水域数です。清掃行動を報酬へ加算しません。
Clean Upの評価結果には、各エピソード・個体の清掃行動回数 `cleaning` も含まれます。

再開時に学習設定の変更を拒否します。既存ログがcheckpointより先まである場合は、
別の `OUTPUT_DIR` が必要です。途中のcheckpointの評価には評価CLIの `--checkpoint` を使います。
`GRADIENT_START_ENV_STEPS` も再開時には変更できません。指定のない旧checkpointは0として扱います。

## 検証

```bash
JAX_PLATFORMS=cpu JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
XLA_FLAGS=--xla_cpu_parallel_codegen_split_count=1 \
python -m unittest discover -s algorithms/FCGradIPPO/tests -t . -v
```

Algorithm 1の独立計算、個体ごとの勾配・clip・Adamの独立性、7体のHarvest・Clean Up PPO更新、
他個体の観測からの独立性、終端・評価・checkpoint再開の一致を確認します。
開始stepの境界、開始前の集団勾配との全学習状態の一致、切り替えをまたぐ再開、
旧checkpointとの互換性、切り替え前後のログも確認します。
短い動作試験は学習の収束を確認するものではありません。
Clean Upの設定合成、修正版観測の必須指定、清掃指標と評価結果も確認します。
adaptiveはNumPyによる条件付き勾配・混合率の独立計算、個体間の更新の独立性、
総報酬スコア、両シナリオでの待機からの切り替え・再開・評価も検証します。

IPPO版が学習できた場合、共有Actorは原因の候補になります。ただし、MAE／MAPPO版とは
Critic、ネットワーク、clip幅なども変わるため、それだけでは共有Actorが原因と特定できません。
共有の効果を特定する比較では、他の条件を固定した追加のablationが必要です。

Reference: [Fair Cooperation in Mixed-Motive Games via Conflict-Aware Gradient Adjustment](https://papers.neurips.cc/paper_files/paper/2025/file/4830f08ffb59c0d49aef99f3a6f4f85f-Paper-Conference.pdf).
