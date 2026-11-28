# 有馬記念 予想モデル（重み付きスコア）

中山芝2500m 向けの決定論的モデル。同じ CSV なら必ず同じ予想になる。
標準ライブラリのみ・外部依存なし。実行は [uv](https://docs.astral.sh/uv/) で行う。

## セットアップ

```powershell
uv sync
```

## 使い方

```powershell
# 予想（--detail でファクター別の寄与も表示）
uv run arima-predict data/2026/entries.csv --detail

# 過去の有馬記念で検証
uv run arima-backtest data/history

# 過去データで重みを調整して保存し、それで予想
uv run arima-backtest data/history --tune --out config/weights.tuned.json
uv run arima-predict data/2026/entries.csv --config config/weights.tuned.json
```

## 過去データの入力

`data/history/arima_2016.csv` 〜 `arima_2025.csv` に入力枠がある（馬番1〜16の行だけ用意済み）。
Excel で開いて、1 年ずつ埋めていく。

```powershell
# 入力状況と不備（馬番重複・範囲外の値・着順の抜けなど）をチェック
uv run arima-check data/history

# 枠を追加で作る（既存ファイルは上書きしない）
uv run arima-template 2011-2015
```

入力のルール:

- **その年の有馬記念の「レース前」に分かっていた値を入れる。** たとえば 2020 年の `nakayama_top3` は
  2020 年有馬記念の前までの成績で、そのレース自体の結果を含めない。`early_pos`・`late_rank_avg` も
  有馬記念の前の直近数走から出す。レース後の情報が混ざると、バックテストの成績が実力以上に良く見える。
- `ability_index` は全年で同じ指数（同じサイトのタイム指数など）を使う。
- 出走が16頭未満の年は、余った行を空のままにしておけばよい（`name` が空の行は無視される）。
- 競走中止・除外は `finish` に 99 を入れる。
- 着順まで入力した年だけがバックテストに使われる。途中の年は自動で除外されるので、少しずつ埋めてよい。
- 主要列（能力・中山成績・位置取り・上がり順位・ローテ）を優先して埋め、血統・定性・オッズは後回しでよい。

動作確認用の **架空データ** が `data/sample/` にある（実在の馬・レースではない）:

```powershell
uv run arima-predict data/sample/entries.csv --detail
```

## テスト

```powershell
uv run pytest                    # 全部（約 12 秒）
uv run pytest tests/unit         # 単体テストだけ（約 1 秒）
uv run pytest -m integration     # 統合テストだけ
```

テストの方針とケース一覧は [docs/test-design.md](docs/test-design.md)、設計は [docs/design.md](docs/design.md)。

## フォルダ構成

| パス | 中身 |
| --- | --- |
| `arima/model.py` | ファクター計算・標準化・勝率(softmax)・連対/複勝率(Harville) |
| `arima/predict.py` | 予想 CLI（`arima-predict`） |
| `arima/backtest.py` | 検証・重み調整 CLI（`arima-backtest`） |
| `arima/template.py` | 入力枠の作成・入力チェック CLI（`arima-template` / `arima-check`） |
| `config/weights.json` | 重みとパラメータ |
| `data/2026/entries.csv` | 2026年の出走表の入力枠（枠順確定後に記入） |
| `data/history/` | 過去の有馬記念 2016〜2025 の入力枠（1年1ファイル、`finish` 列付き） |
| `data/sample/` | 架空の動作確認用データ |
| `tests/unit/` | 単体テスト |
| `tests/integration/` | 統合テスト（コマンドを別プロセスで実行） |
| `docs/` | 設計書・テスト設計書 |

## CSV の列

空欄は「平均扱い」(z=0) になるので、分からない項目は空けてよい。

| 列 | 意味 | 例 | ファクター |
| --- | --- | --- | --- |
| `name` | 馬名 | | |
| `umaban` | 馬番 (1〜16) | 3 | 枠順 |
| `age` | 年齢 | 4 | 年齢（6歳以上を減点） |
| `carried` | 斤量 kg | 58 | 斤量 |
| `jockey` | 騎手名（表示用） | | |
| `ability_index` | 能力指数。**全馬で同じ物差し** を使う（直近3走のベストのタイム指数など） | 112 | 能力 |
| `nakayama_starts` | 中山での出走数 | 4 | 中山適性 |
| `nakayama_top3` | 中山での3着内数 | 2 | 中山適性 |
| `similar_race_top3` | 有馬記念・日経賞・宝塚記念など同系統の重賞での3着内数 | 1 | 中山適性 |
| `early_pos` | 序盤の位置。直近数走の1〜2角通過順位÷頭数の平均（0=先頭, 1=最後方） | 0.2 | 位置取り・展開 |
| `late_rank_avg` | 直近3走の上がり3F順位の平均（小さいほど良い） | 3.3 | 持続力 |
| `weeks_since_last` | 前走からの週数 | 4 | ローテ |
| `autumn_starts` | 秋に走った回数（有馬を含む。秋3戦目なら 3） | 3 | ローテ |
| `jockey_top3_rate` | 騎手の中山芝重賞での複勝率 (0〜1) | 0.32 | 騎手 |
| `pedigree_score` | 血統評価（任意。自分の物差しで数値化） | | 血統 |
| `qualitative_score` | 調教・陣営コメント・当日の馬場などの評価（任意。-2〜+2 など） | | 定性 |
| `odds` | 単勝オッズ（任意。入れると期待値を表示） | 8.5 | — |
| `finish` | 確定着順（**過去データのみ**） | 1 | — |

`qualitative_score` は、パドック・調教・コメントを LLM に **固定のルールで** 点数化させて入れる想定（定性情報を扱う層）。

## モデルの中身

1. **展開推定**: `early_pos <= 0.25` の先行馬が 5 頭以上ならハイペース、2 頭以下ならスロー。
   スローなら前の馬の評価を上げ、ハイなら下げる。ハナ争いをする馬（0.1 以下）はハイペースで追加減点。
2. **ファクター**: 能力 / 中山適性 / 枠順（馬番10番から外ほど減点）/ 位置取り / 持続力 /
   ローテ（中4〜9週が理想、秋3戦目以上は減点）/ 年齢 / 斤量 / 騎手 / 血統 / 定性。
3. 各ファクターを出走馬の中で z 値に標準化（斤量・年齢は固定の物差し）→ 重みを掛けて合計。
4. 勝率は `softmax(スコア / temperature)`、連対率・複勝率は Harville 公式で厳密計算。

## 注意

- **初期の重みは仮の値**。実データで `--tune` するまで、根拠のある数字ではない。
- 有馬記念は年 1 回なので、10〜20 年分でも 10〜20 レースしかない。調整しすぎると過去に合わせ込むだけになる。
  そのため `--tune` は「1 年抜いて調整 → 抜いた年で評価」を全年で行い、調整に使っていない年での成績を表示する。
  `--l2` を大きくするほど初期の重みから動きにくくなる。
- モデルの勝率はオッズ（市場の見立て）より極端になりやすい。期待値 > 1 の馬をそのまま買う前に、
  バックテストで勝率の当たり具合（平均対数尤度）を確認すること。
- 過去の有馬記念と同じ年の他のG1（日経賞・天皇賞(春)・宝塚記念など）も、同じ形式で入れれば学習データを増やせる
  （ただしコース条件が違うぶん、効き方は変わる）。
