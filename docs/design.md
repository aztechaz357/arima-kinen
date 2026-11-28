# 有馬記念 予想モデル 設計書

| 項目 | 内容 |
| --- | --- |
| 対象 | `arima-kinen` v0.1.0（`arima/` パッケージ） |
| 対象レース | 有馬記念（中山芝2500m・内回り・コーナー6回・直線310m） |
| 方式 | 重み付きスコアモデル（決定論的） |
| 実行環境 | Python 3.12 / uv。外部ライブラリなし |
| 更新日 | 2026-11-29 |
| テスト | [テスト設計書](test-design.md) |
| 用語 | [用語集](glossary.md) |

## 目次

<!-- toc -->

- [1. 目的と方針](#1-目的と方針)
  - [1.1. 目的](#11-目的)
  - [1.2. 設計方針](#12-設計方針)
  - [1.3. 範囲外](#13-範囲外)
- [2. 全体構成](#2-全体構成)
  - [2.1. モジュール構成](#21-モジュール構成)
  - [2.2. 依存関係](#22-依存関係)
- [3. クラス図](#3-クラス図)
  - [3.1. クラスの説明](#31-クラスの説明)
  - [3.2. ファクター一覧（`FACTORS`）](#32-ファクター一覧factors)
- [4. アクティビティ図](#4-アクティビティ図)
  - [4.1. 予想（`arima-predict`）](#41-予想arima-predict)
    - [4.1.1. ポイント](#411-ポイント)
  - [4.2. バックテストと重み調整（`arima-backtest --tune`）](#42-バックテストと重み調整arima-backtest---tune)
  - [4.3. 重み調整の中身（`tune`：座標探索）](#43-重み調整の中身tune座標探索)
    - [4.3.1. 目的関数](#431-目的関数)
  - [4.4. 入力チェック（`arima-check`）](#44-入力チェックarima-check)
- [5. シーケンス図](#5-シーケンス図)
  - [5.1. 予想](#51-予想)
  - [5.2. バックテストと重み調整](#52-バックテストと重み調整)
  - [5.3. 入力枠の作成とチェック](#53-入力枠の作成とチェック)
- [6. 状態遷移図](#6-状態遷移図)
  - [6.1. 過去データ CSV（1 年分）の状態](#61-過去データ-csv1-年分の状態)
  - [6.2. 1 シーズンの運用（重みと出走表）](#62-1-シーズンの運用重みと出走表)
    - [6.2.1. 説明](#621-説明)
  - [6.3. 展開（ペース）の判定](#63-展開ペースの判定)
- [7. 確率計算の詳細](#7-確率計算の詳細)
  - [7.1. 勝率（softmax）](#71-勝率softmax)
  - [7.2. 連対率・複勝率（Harville 公式）](#72-連対率複勝率harville-公式)
- [8. 買い目の選択肢（`arima-bets`）](#8-買い目の選択肢arima-bets)
  - [8.1. 目的](#81-目的)
  - [8.2. 処理の流れ](#82-処理の流れ)
  - [8.3. 券種と当たり判定](#83-券種と当たり判定)
  - [8.4. オッズの決め方](#84-オッズの決め方)
  - [8.5. 選択肢](#85-選択肢)
    - [8.5.1. 評価指標](#851-評価指標)
  - [8.6. クラス](#86-クラス)
  - [8.7. シーケンス](#87-シーケンス)
- [9. 設定（`config/weights.json`）](#9-設定configweightsjson)
  - [9.1. `weights`](#91-weights)
  - [9.2. `params`](#92-params)
- [10. エラー処理](#10-エラー処理)
- [11. 既知の制約と今後の拡張](#11-既知の制約と今後の拡張)

<!-- /toc -->

---

## 1. 目的と方針

### 1.1. 目的

出走馬ごとのデータ（CSV）から、各馬の **勝率・連対率・複勝率** と、オッズがあれば **期待値** を出す。
過去の有馬記念で成績を検証し、ファクターの重みを調整できるようにする。

### 1.2. 設計方針

| 方針 | 理由と実現方法 |
| --- | --- |
| **決定論的** | 同じ CSV と同じ設定なら必ず同じ結果にする。乱数を使わず、複勝率は Harville 公式で厳密計算し、重みの調整も座標探索（乱数なし）で行う。 |
| **説明できる** | 予想の根拠をファクター別の寄与として表示できるように、スコアを「重み × z 値」の単純な合計にする。 |
| **欠損に強い** | 手入力なので空欄が出る。空欄は z = 0（出走馬の平均扱い）にして、その項目だけ予想に影響しないようにする。 |
| **過去への合わせ込みを防ぐ** | 有馬記念は年1回で、学習データは10〜20レースしかない。重み調整は leave-one-year-out で評価し、L2 正則化で初期の重みから離れすぎないようにする。 |
| **依存を持たない** | 標準ライブラリのみ。`uv sync` だけで動く。 |

### 1.3. 範囲外

- データの自動取得（スクレイピング）。入力は手入力 CSV。
- 馬券の購入。
- 定性情報（調教・コメント）の点数化そのもの。点数化した結果を `qualitative_score` 列で受け取るだけ。

---

## 2. 全体構成

### 2.1. モジュール構成

| モジュール | 役割 | コマンド |
| --- | --- | --- |
| `arima/model.py` | ドメインモデル・ファクター計算・確率計算（中核） | — |
| `arima/predict.py` | 出走表から予想を出して表示する | `arima-predict` |
| `arima/backtest.py` | 過去レースで検証し、重みを調整する | `arima-backtest` |
| `arima/template.py` | 入力枠 CSV の作成と入力チェック | `arima-template` / `arima-check` |
| `arima/bets.py` | 券種ごとの的中確率・オッズ・買い方の選択肢と予算配分・評価 | — |
| `arima/report.py` | 買い目の選択肢をターミナル用の文字列と HTML にする | — |
| `arima/advise.py` | 出走表から買い目の選択肢を作って表示・保存する | `arima-bets` |
| `config/weights.json` | 重み（`weights`）とパラメータ（`params`） | — |
| `data/` | 出走表・過去データ・架空サンプル | — |

### 2.2. 依存関係

```mermaid
flowchart LR
    subgraph CLI["コマンド（uv run）"]
        P["arima-predict<br/>predict.py"]
        B["arima-backtest<br/>backtest.py"]
        T["arima-template / arima-check<br/>template.py"]
        A["arima-bets<br/>advise.py"]
    end
    M["model.py<br/>（中核ロジック）"]
    BT["bets.py<br/>（券種・オッズ・選択肢）"]
    R["report.py<br/>（文字列・HTML）"]
    CFG[("config/weights.json")]
    E[("data/2026/entries.csv")]
    O[("data/2026/odds.csv")]
    H[("data/history/*.csv")]
    HTML[("reports/*.html")]

    P --> M
    B --> M
    A --> M
    A --> BT
    A --> R
    BT --> M
    A -. 読む .-> O
    A -. 書く .-> HTML
    P -. 読む .-> CFG
    B -. 読む / 書く .-> CFG
    P -. 読む .-> E
    B -. 読む .-> H
    T -. 作る / 検査 .-> E
    T -. 作る / 検査 .-> H
```

`template.py` は `model.py` に依存しない。入力枠を作る・検査する処理は、予想ロジックが変わっても影響を受けない。

---

## 3. クラス図

Python のコードは「データを持つ dataclass」と「関数を持つモジュール」で構成している。
クラス図ではモジュールを `<<module>>` として表す。

```mermaid
classDiagram
    direction LR

    class Horse {
        <<dataclass>>
        +str name
        +int umaban
        +int age
        +float carried
        +str jockey
        +float ability_index
        +float nakayama_starts
        +float nakayama_top3
        +float similar_race_top3
        +float early_pos
        +float late_rank_avg
        +float weeks_since_last
        +float autumn_starts
        +float jockey_top3_rate
        +float pedigree_score
        +float qualitative_score
        +float odds
        +int finish
        +dict raw
    }

    class Result {
        <<dataclass>>
        +Horse horse
        +float score
        +dict contrib
        +float win
        +float top2
        +float top3
        +ev() float
    }

    class Prediction {
        <<dataclass>>
        +str pace
        +int n_front
        +list~Result~ results
    }

    class Race {
        <<dataclass>>
        +str name
        +dict z
        +list~int~ finish
    }

    class Config {
        <<json>>
        +dict weights
        +dict params
    }

    class model {
        <<module>>
        +FACTORS
        +FIXED_SCALE
        +load_entries(path) list~Horse~
        +load_config(path) Config
        +estimate_pace(horses, p) tuple
        +raw_factors(h, pace, p) dict
        +factor_zscores(horses, p) tuple
        +softmax(scores, temperature) list
        +harville_place_probs(win) tuple
        +predict(horses, cfg) Prediction
    }

    class predict_cli {
        <<module>>
        +main() int
    }

    class backtest {
        <<module>>
        +load_races(folder, params) list~Race~
        +win_probs(race, weights, t) list
        +top3_loglik(race, weights, t) float
        +objective(races, weights, t, base, l2) float
        +tune(races, cfg, l2, rounds) Config
        +evaluate(race, weights, t) dict
        +main() int
    }

    class template {
        <<module>>
        +ENTRY_COLUMNS
        +HISTORY_COLUMNS
        +CORE
        +write_template(path, columns, force) bool
        +check_file(path) tuple
        +template_main() int
        +check_main() int
    }

    Prediction "1" *-- "1..16" Result : results
    Result "1" --> "1" Horse : horse
    model ..> Horse : 作る
    model ..> Prediction : 作る
    model ..> Config : 読む
    predict_cli ..> model : 使う
    backtest ..> model : 使う
    backtest ..> Race : 作る
    backtest ..> Config : 調整して出力
```

### 3.1. クラスの説明

| クラス | 説明 |
| --- | --- |
| `Horse` | CSV の 1 行 = 1 頭。数値列は空欄なら `None`。`finish` は過去データのみ。`raw` はファクターの「生の値」を計算後に入れる作業領域。 |
| `Result` | 1 頭分の予想結果。総合スコア・ファクター別寄与（`contrib`）・勝率・連対率・複勝率を持つ。`ev` は勝率 × 単勝オッズ（オッズがなければ `None`）。 |
| `Prediction` | 1 レース分の予想。推定したペースと、スコア順に並んだ `Result` の一覧。 |
| `Race` | バックテスト用の 1 レース。重みに依存しない z 値を **先に計算して保持** しておき、重み調整のたびに再計算しないようにしている（高速化）。 |
| `Config` | `weights.json` の中身。`weights` は 11 ファクターの重み、`params` は温度・ペース判定のしきい値・減点量など。 |

### 3.2. ファクター一覧（`FACTORS`）

すべて「大きいほど有利」になるように符号をそろえてから標準化する。

| キー | 表示名 | 生の値の計算 | 入力列 |
| --- | --- | --- | --- |
| `ability` | 能力 | `ability_index` そのまま | ability_index |
| `course` | 中山適性 | `(中山3着内+1)/(中山出走+3)` + `0.1 × min(同系統重賞3着内, 3)` | nakayama_starts, nakayama_top3, similar_race_top3 |
| `gate` | 枠順 | `-max(0, 馬番-9)^1.3`（10番から外ほど減点） | umaban |
| `position` | 位置取り | `-early_pos × ペース倍率`、ハイペースで `early_pos ≤ 0.1` はさらに `-0.3` | early_pos |
| `sustain` | 持続力 | `-late_rank_avg` | late_rank_avg |
| `rotation` | ローテ | 中4週未満 `-0.25/週`、中9週超 `-0.08/週`、秋3戦目以上 `-0.6/戦` | weeks_since_last, autumn_starts |
| `age` | 年齢 | `-max(0, 年齢-5)` | age |
| `carried` | 斤量 | `-斤量` | carried |
| `jockey` | 騎手 | `jockey_top3_rate` そのまま | jockey_top3_rate |
| `pedigree` | 血統 | `pedigree_score` そのまま | pedigree_score |
| `qualitative` | 定性 | `qualitative_score` そのまま | qualitative_score |

`course` の `(x+1)/(n+3)` は、出走数が少ない馬の率が極端（1戦1勝 = 100% など）にならないよう、平均寄りに縮める補正。

---

## 4. アクティビティ図

### 4.1. 予想（`arima-predict`）

```mermaid
flowchart TD
    S([開始]) --> A["CSV を読む<br/>load_entries"]
    A --> V{"出走馬が 1 頭以上<br/>かつ馬番の重複なし?"}
    V -- いいえ --> ERR["入力エラーを表示"] --> X1([終了 コード1])
    V -- はい --> C["weights.json を読む<br/>load_config"]
    C --> PACE["先行馬を数える<br/>early_pos ≤ 0.25 の頭数"]
    PACE --> PJ{"先行馬の頭数"}
    PJ -- "5頭以上" --> HI["ハイペース"]
    PJ -- "2頭以下" --> SL["スローペース"]
    PJ -- "3〜4頭" --> MI["ミドルペース"]
    HI --> RAW
    SL --> RAW
    MI --> RAW
    RAW["各馬の生の値を計算<br/>raw_factors（11 ファクター）"] --> Z["ファクターごとに z 値へ標準化<br/>空欄は 0、斤量・年齢は固定の物差し"]
    Z --> SC["総合スコア = Σ 重み × z 値"]
    SC --> W["勝率 = softmax(スコア ÷ 温度)"]
    W --> PL["連対率・複勝率を Harville 公式で計算"]
    PL --> SORT["スコア順に並べる"]
    SORT --> OD{"オッズ列がある?"}
    OD -- はい --> EV["期待値 = 勝率 × 単勝オッズ<br/>1.0 超に ★"]
    OD -- いいえ --> OUT
    EV --> OUT["印・順位・確率を表示"]
    OUT --> DT{"--detail?"}
    DT -- はい --> DET["ファクター別寄与を表示"] --> X0([終了 コード0])
    DT -- いいえ --> X0
```

#### 4.1.1. ポイント

- ペースは馬ごとではなく **レース全体で 1 回だけ** 決め、全馬の `position` の計算に使う。
- 標準化は「その年の出走馬の中での相対評価」。同じ能力指数 110 でも、相手が強い年は評価が下がる。

### 4.2. バックテストと重み調整（`arima-backtest --tune`）

```mermaid
flowchart TD
    S([開始]) --> C["weights.json を読む"]
    C --> L["history の CSV を順に読む"]
    L --> F{"着順が入力済み?"}
    F -- いいえ --> SK["除外リストに入れる"] --> NX
    F -- はい --> PZ["z 値を事前計算して Race にする"] --> NX
    NX{"次のファイルがある?"}
    NX -- はい --> L
    NX -- いいえ --> R0{"Race が 1 件以上?"}
    R0 -- いいえ --> E1(["「入力済みの CSV がない」と表示して終了"])
    R0 -- はい --> BASE["現在の重みで全年を評価して表示"]
    BASE --> TQ{"--tune?"}
    TQ -- いいえ --> X0([終了])
    TQ -- はい --> N3{"3 レース以上?"}
    N3 -- いいえ --> E2([エラー終了])
    N3 -- はい --> LOO

    subgraph LOO["leave-one-year-out"]
        direction TB
        L1["1 年を検証用に抜く"] --> L2["残りの年で tune"]
        L2 --> L3["抜いた年を調整後の重みで評価"]
        L3 --> L4{"全年終わった?"}
        L4 -- いいえ --> L1
    end

    LOO --> REP["調整に使っていない年での成績を表示"]
    REP --> ALL["全年で tune して最終の重みを作る"]
    ALL --> OUTQ{"--out 指定あり?"}
    OUTQ -- はい --> SAVE["重みを JSON に保存"] --> X0
    OUTQ -- いいえ --> X0
```

### 4.3. 重み調整の中身（`tune`：座標探索）

```mermaid
flowchart TD
    S([開始]) --> I["w = 初期の重み、t = 温度、step = 0.4<br/>best = objective(w, t)"]
    I --> RND{"ラウンド < 6?"}
    RND -- いいえ --> RET(["w と t を返す"])
    RND -- はい --> LOOP["改善フラグ = false"]
    LOOP --> FK["各ファクター k について<br/>w[k] ± step を試す（0 未満は 0）"]
    FK --> FT["温度 t × (1 + step/2) と ÷ (1 + step/2) を試す"]
    FT --> IMP{"1 回でも改善した?"}
    IMP -- はい --> LOOP
    IMP -- いいえ --> HALF["step を半分にする"] --> RND
```

#### 4.3.1. 目的関数

```
objective = 平均(実際の 1→2→3 着が出る対数尤度) − l2 × Σ (w[k] − 初期w[k])²
```

- 対数尤度は Plackett-Luce モデルで計算する（1着の勝率 × 残りの中での2着の勝率 × …）。
- 重みは 0 以上に制限する。ファクターの向き（大きいほど有利）は設計で決めており、調整で逆転させない。

### 4.4. 入力チェック（`arima-check`）

```mermaid
flowchart TD
    S([開始]) --> R["CSV を読む"]
    R --> COL{"必要な列がそろっている?"}
    COL -- いいえ --> P1["問題: 列が足りない"]
    COL -- はい --> ROWS
    P1 --> ROWS{"馬名のある行がある?"}
    ROWS -- いいえ --> U["状態: 未入力"] --> OUT
    ROWS -- はい --> DUP["馬番の重複を調べる"]
    DUP --> RNG["値を調べる<br/>数値か / early_pos と騎手複勝率が 0〜1 か<br/>中山3着内 ≤ 中山出走 か"]
    RNG --> HIS{"finish 列がある?<br/>（過去データ）"}
    HIS -- いいえ --> FILL
    HIS -- はい --> FIN["着順を調べる<br/>未入力 / 1〜3着が各1頭か / 重複 / 空欄"]
    FIN --> FILL["主要列の入力率を計算"]
    FILL --> OUT["OK / NG と問題点を表示"]
    OUT --> X([次のファイルへ])
```

---

## 5. シーケンス図

### 5.1. 予想

```mermaid
sequenceDiagram
    actor U as ユーザー
    participant CLI as predict.main
    participant M as model
    participant FS as ファイル

    U->>CLI: uv run arima-predict entries.csv --detail
    CLI->>M: load_config(weights.json)
    M->>FS: 読む
    FS-->>M: JSON
    M-->>CLI: cfg
    CLI->>M: load_entries(entries.csv)
    M->>FS: 読む
    FS-->>M: CSV 行
    alt 出走馬なし or 馬番重複
        M-->>CLI: ValueError
        CLI-->>U: 入力エラー（コード1）
    else 正常
        M-->>CLI: list[Horse]
        CLI->>M: predict(horses, cfg)
        M->>M: factor_zscores → estimate_pace
        loop 各馬
            M->>M: raw_factors(h, pace)
        end
        M->>M: _zscores（ファクターごと）
        M->>M: スコア = Σ 重み × z
        M->>M: softmax → 勝率
        M->>M: harville_place_probs → 連対率・複勝率
        M-->>CLI: Prediction
        CLI-->>U: 予想表・期待値・寄与
    end
```

### 5.2. バックテストと重み調整

```mermaid
sequenceDiagram
    actor U as ユーザー
    participant CLI as backtest.main
    participant BT as backtest
    participant M as model
    participant FS as ファイル

    U->>CLI: uv run arima-backtest data/history --tune --out tuned.json
    CLI->>M: load_config
    CLI->>BT: load_races(history)
    loop 各 CSV
        BT->>M: load_entries
        alt 着順あり
            BT->>M: factor_zscores
            M-->>BT: z 値
            BT->>BT: Race を作る
        else 未入力
            BT->>BT: 除外リストへ
        end
    end
    BT-->>CLI: list[Race]
    CLI->>BT: evaluate（現在の重み・全年）
    CLI-->>U: 現在の成績

    loop 各年 i（leave-one-year-out）
        CLI->>BT: tune(i 以外の年)
        BT->>BT: 座標探索で objective を最大化
        BT-->>CLI: 調整後の重み
        CLI->>BT: evaluate(i 年)
    end
    CLI-->>U: 調整に使っていない年での成績

    CLI->>BT: tune(全年)
    BT-->>CLI: 最終の重み
    CLI->>FS: tuned.json に保存
    CLI-->>U: 重みの変化と保存先
```

### 5.3. 入力枠の作成とチェック

```mermaid
sequenceDiagram
    actor U as ユーザー
    participant T as template
    participant FS as ファイル
    participant X as Excel

    U->>T: uv run arima-template 2016-2025
    loop 各年
        T->>FS: 既にある?
        alt ない or --force
            T->>FS: arima_年.csv を作る（BOM付き・馬番1〜16）
        else ある
            T-->>U: スキップ
        end
    end
    U->>X: CSV を開いて入力
    X->>FS: 保存
    U->>T: uv run arima-check data/history
    T->>FS: 読む
    T-->>U: OK / NG と問題点
```

---

## 6. 状態遷移図

### 6.1. 過去データ CSV（1 年分）の状態

```mermaid
stateDiagram-v2
    [*] --> 未作成
    未作成 --> 未入力 : arima-template
    未入力 --> 入力中 : 馬名を入れる
    入力中 --> 入力中 : 列を追加で埋める
    入力中 --> 要修正 : arima-check で NG
    要修正 --> 入力中 : 直す
    入力中 --> 着順入力済み : finish を入れる
    着順入力済み --> 要修正 : arima-check で NG
    着順入力済み --> 検証対象 : arima-check で OK
    検証対象 --> 入力中 : 値を見直す
    検証対象 --> [*]

    note right of 未入力
        バックテストでは除外される
        （エラーにはならない）
    end note
    note right of 検証対象
        backtest と tune に使われる
    end note
```

| 状態 | 意味 | バックテストでの扱い |
| --- | --- | --- |
| 未作成 | ファイルがない | — |
| 未入力 | 馬番だけの枠 | 除外 |
| 入力中 | 馬名あり、着順なし | 除外 |
| 要修正 | チェックで問題が見つかった | 着順があれば使われてしまうので、直してから使う |
| 着順入力済み | 着順まであるが未チェック | 使われる |
| 検証対象 | チェック OK | 使われる |

> バックテストが「使うかどうか」を決める条件は **着順が入っていて、1 着の馬がいるか** だけ。
> チェック OK かどうかは見ていないので、`arima-check` を通してから実行する運用にする。

### 6.2. 1 シーズンの運用（重みと出走表）

```mermaid
stateDiagram-v2
    [*] --> 重みの準備
    [*] --> 出走表

    state 重みの準備 {
        [*] --> 仮の重み
        仮の重み --> 検証済み : 過去データで arima-backtest
        検証済み --> 調整済み : --tune --out
        調整済み --> 検証済み : 過去データを追加・修正
    }

    state 出走表 {
        [*] --> 枠順未確定
        枠順未確定 --> 出走表入力済み : 枠順確定後に entries.csv を記入
        出走表入力済み --> オッズ入力済み : 前日〜当日に odds を記入
        オッズ入力済み --> オッズ入力済み : オッズ更新
    }

    重みの準備 --> 予想確定 : 調整済みの重みで
    出走表 --> 予想確定 : arima-predict
    予想確定 --> 結果記録 : レース後に finish を記入
    結果記録 --> [*] : 翌年の過去データになる
```

#### 6.2.1. 説明

- 予想は「重みが調整済み」かつ「出走表が入力済み」になってから出す。オッズがあれば期待値もつく。
- 重みと出走表は **並行して** 準備する。重みは 12 月前半までに過去データで固め、出走表は枠順確定後に入れる。
- オッズは直前まで動くので、`オッズ入力済み` は何度でも更新してよい（期待値だけが変わり、スコアと勝率は変わらない）。
- レース後に `entries.csv` に着順を入れて `data/history/arima_2026.csv` として保存すれば、翌年の学習データになる。

### 6.3. 展開（ペース）の判定

```mermaid
stateDiagram-v2
    direction LR
    [*] --> 先行馬を数える
    先行馬を数える --> スロー : 2頭以下
    先行馬を数える --> ミドル : 3〜4頭
    先行馬を数える --> ハイ : 5頭以上

    スロー : 位置取りの効き ×1.3
    スロー : 前の馬が有利
    ミドル : 位置取りの効き ×1.0
    ハイ : 位置取りの効き ×0.6
    ハイ : ハナ争いする馬（early_pos ≤ 0.1）は −0.3
```

先行馬 = `early_pos ≤ 0.25`（序盤で前から 4 分の 1 以内）の馬。しきい値と倍率はすべて `params` で変えられる。

---

## 7. 確率計算の詳細

### 7.1. 勝率（softmax）

```
勝率_i = exp(スコア_i / 温度) / Σ_j exp(スコア_j / 温度)
```

温度が小さいほど上位馬に確率が集中する。温度も `--tune` で調整される。

### 7.2. 連対率・複勝率（Harville 公式）

1 着の確率が決まれば、2 着・3 着は「残った馬の中で勝つ確率」として計算する。

```
P(a が1着, b が2着)            = p_a × p_b / (1 − p_a)
P(a が1着, b が2着, c が3着)   = P(a,b) × p_c / (1 − p_a − p_b)
```

すべての並び（16 頭なら 16 × 15 × 14 = 3,360 通り）を足し合わせるので、乱数を使わず厳密に出る。

> Harville 公式は人気馬の 2・3 着率を高めに出しやすいことが知られている。
> 改善するなら、2 着・3 着の計算で温度を変える方式（Henery / Stern）を検討する。

---

## 8. 買い目の選択肢（`arima-bets`）

### 8.1. 目的

予想の確率から「何を・どれだけ・どう買うか」を、性格の違う複数の選択肢として示す。
どれか 1 つを選ぶ前提で、各選択肢とも予算内で金額を決める。馬券の購入はしない。

### 8.2. 処理の流れ

```mermaid
flowchart TD
    S([開始]) --> P["予想（predict）<br/>各馬の勝率"]
    P --> O["1〜3着の全ての並びの確率<br/>order_probs（Harville、16頭で 3,360 通り）"]
    O --> T["券種ごとの的中確率の表<br/>bet_tables"]
    T --> OD{"オッズは?"}
    OD -- "オッズ表あり" --> R1["実際のオッズ"]
    OD -- "単勝オッズのみ" --> R2["単勝は実際、他は推定<br/>（市場の確率と控除率から）"]
    OD -- "なし" --> R3["必要オッズだけ示す"]
    R1 --> PL
    R2 --> PL
    R3 --> PL
    PL["選択肢を作る<br/>堅実 / バランス / 高配当 / 期待値 / 見送り"] --> AL["予算を 100 円単位で配分"]
    AL --> EV["全ての並びを数え上げて評価<br/>的中率・期待回収率・プラスになる確率・払戻の幅"]
    EV --> OUT["ターミナルに表示、--html で HTML を保存"]
    OUT --> X([終了])
```

### 8.3. 券種と当たり判定

1〜3着が a → b → c のときの当たり（`hits`）。

| 券種 | 当たり | 順序 | 控除率 |
| --- | --- | --- | --- |
| 単勝 | 1着 | — | 20% |
| 複勝 | 3着以内（5〜7頭は2着以内、4頭以下は発売なし） | — | 20% |
| 馬連 | 1・2着の2頭（順不同） | なし | 22.5% |
| ワイド | 2頭とも3着以内 | なし | 22.5% |
| 馬単 | 1着 → 2着 | あり | 25% |
| 三連複 | 1〜3着の3頭（順不同） | なし | 25% |
| 三連単 | 1着 → 2着 → 3着 | あり | 27.5% |

枠連は枠の割り当てが必要なため対象外。

### 8.4. オッズの決め方

優先順位は **オッズ表（`--odds`）> 出走表の単勝オッズ > 推定**。

推定オッズは、単勝オッズから市場の勝率（`1/オッズ` を合計 1 に正規化）を求め、
モデルと同じ Harville 公式で買い目の市場の確率を出して、控除率を引いて計算する。

```
推定オッズ = (1 − 控除率) ÷ 市場の確率   （0.1 未満切り捨て、最低 1.0）
```

オッズが 1 つもなければ期待値は出さず、`必要オッズ = 1 ÷ 的中確率` を示す。

オッズ表（`data/2026/odds.csv`）の形式:

| 列 | 例 | 説明 |
| --- | --- | --- |
| `type` | 馬連 | 券種 |
| `combo` | `3-7`、`3→7→1` | 馬番。区切りは `-` `→` `>` など何でもよい。順序のない券種は並べ替える |
| `odds` | 12.5 | オッズ（1.0 以上）。複勝・ワイドは幅の下限を入れる |

### 8.5. 選択肢

| 選択肢 | 買い目 | 金額の配分 |
| --- | --- | --- |
| 堅実 | 複勝 ◎、ワイド ◎-○・◎-▲（3点） | 払戻がそろうように（オッズがなければ均等） |
| バランス | 三連複 上位5頭ボックス（10点） | 同上 |
| 高配当 | 三連単 1着 ◎○ / 2着 ◎○▲ / 3着 上位5頭（12点） | 同上 |
| 期待値 | 単勝・複勝（全馬）、馬連・ワイド・馬単・三連複（上位6頭）、三連単（上位5頭）から、期待値 1.2 以上・的中確率 1% 以上を最大 8 点 | 1/4 ケリー、1点は予算の 25% まで。予算は使い切らない |
| 見送り | なし | 0 円 |

- **払戻がそろうように**: 金額をオッズの逆数に比例させる。どれが当たっても払戻がほぼ同じになる。
- **1/4 ケリー**: `f = (的中確率 × オッズ − 1) ÷ (オッズ − 1)` の 1/4 を予算に掛ける。
- 予算が `点数 × 100 円` に足りない選択肢は、買い目だけ示して「予算不足」と表示する。
- 期待値の選択肢で条件を満たす買い目がなければ、見送りを勧める。

#### 8.5.1. 評価指標

全ての着順（3,360 通り）について払戻を計算し、確率で重み付けして集計する。
複勝とワイドのように同時に当たる買い目も、重複せずに正しく数えられる。

| 指標 | 計算 |
| --- | --- |
| 的中率 | どれか 1 つ以上が当たる着順の確率の合計 |
| 期待回収率 | Σ 確率 × 払戻 ÷ 購入額 |
| プラスになる確率 | 払戻 > 購入額 になる着順の確率の合計（トリガミを除く） |
| 当たったときの払戻 | 当たる着順での払戻の最小〜最大 |

### 8.6. クラス

```mermaid
classDiagram
    direction LR
    class Bet {
        <<frozen dataclass>>
        +str type
        +tuple horses
        +of(type, horses) Bet
        +combo str
        +key str
    }
    class Odds {
        <<frozen dataclass>>
        +float value
        +str source
    }
    class Ticket {
        <<dataclass>>
        +Bet bet
        +int stake
        +float prob
        +Odds odds
        +ev float
        +break_even float
    }
    class Plan {
        <<dataclass>>
        +str key
        +str short
        +str title
        +list~str~ how_to_buy
        +list~Ticket~ tickets
        +str note
        +int total
        +float hit_prob
        +float expected_return
        +float profit_prob
        +roi float
    }
    class BetBook {
        +int n
        +list ranking
        +dict orders
        +dict model
        +dict market
        +odds_mode str
        +prob(bet) float
        +odds(bet) Odds
        +ticket(bet, stake) Ticket
    }
    class ValueRule {
        <<frozen dataclass>>
        +float min_ev
        +float min_prob
        +float kelly_fraction
        +float max_share
        +int max_tickets
    }
    Ticket --> Bet
    Ticket --> Odds
    Plan "1" *-- "0..*" Ticket
    BetBook ..> Ticket : 作る
    BetBook ..> Prediction : 使う
```

### 8.7. シーケンス

```mermaid
sequenceDiagram
    actor U as ユーザー
    participant A as advise.main
    participant M as model
    participant B as bets
    participant R as report
    participant FS as ファイル

    U->>A: uv run arima-bets entries.csv --budget 10000 --odds odds.csv --html reports/bets.html
    A->>M: load_entries / load_config / predict
    M-->>A: Prediction
    opt --odds あり
        A->>B: load_odds_table(odds.csv)
        B-->>A: オッズ表
    end
    A->>B: BetBook(prediction, オッズ表)
    B->>B: order_probs → bet_tables（モデル・市場）
    A->>B: build_plans(book, 予算)
    loop 5 つの選択肢
        B->>B: 買い目を作る → 配分 → evaluate
    end
    B-->>A: list[Plan]
    A->>R: render_text
    R-->>U: 比較表と買い方
    opt --html あり
        A->>R: render_html
        A->>FS: HTML を保存
    end
```

---

## 9. 設定（`config/weights.json`）

### 9.1. `weights`

| キー | 初期値 | 備考 |
| --- | --- | --- |
| ability | 1.00 | 基準 |
| course | 0.45 | |
| position | 0.40 | |
| gate | 0.35 | |
| sustain | 0.35 | |
| rotation | 0.25 | |
| age | 0.20 | |
| carried | 0.20 | |
| jockey | 0.20 | |
| qualitative | 0.15 | |
| pedigree | 0.10 | |

初期値は仮の値で、実データでの `--tune` を前提とする。

### 9.2. `params`

| キー | 初期値 | 意味 |
| --- | --- | --- |
| temperature | 0.9 | softmax の温度 |
| gate_penalty_from | 10 | この馬番から減点 |
| gate_penalty_power | 1.3 | 外枠減点の曲がり具合 |
| front_threshold | 0.25 | 先行馬とみなす early_pos |
| high_pace_front_count | 5 | ハイペースとする先行馬の数 |
| slow_pace_front_count | 2 | スローとする先行馬の数 |
| pace_position_mult | slow 1.3 / middle 1.0 / high 0.6 | 位置取りの効き |
| high_pace_leader_penalty | 0.3 | ハイペース時のハナ争いの減点 |
| ideal_weeks_min / max | 4 / 9 | 理想の間隔（週） |
| autumn_third_start_penalty | 0.6 | 秋3戦目以降の減点（1戦ごと） |
| age_penalty_from | 6 | この年齢から減点 |
| similar_race_bonus | 0.1 | 同系統重賞の3着内1回あたりの加点 |

`params` は `--tune` の対象外（温度を除く）。変えると z 値が変わるため、変えたらバックテストをやり直す。

---

## 10. エラー処理

| 場面 | 挙動 |
| --- | --- |
| 出走表が空・馬番重複 | `arima-predict` が「入力エラー」を表示してコード 1 で終了 |
| 過去データが未入力 | `arima-backtest` が除外して続行。全て未入力なら説明を表示して終了 |
| 着順はあるが 1 着の馬がいない | `arima-backtest` が理由付きで除外して続行 |
| 勝率 1.0 の馬がいる（極端なスコア差） | Harville 計算の前に勝率へ下限 1e-9 を付けて正規化し直し、0 除算を防ぐ |
| `--tune` で 3 レース未満 | エラー終了 |
| 数値でない値 | `arima-check` が NG として報告。`arima-predict` も「入力エラー」で終了 |
| 範囲外の値（early_pos > 1 など） | `arima-check` が NG として報告。`arima-predict` はそのまま計算してしまうので、事前にチェックする |
| 標準偏差が 0（全馬同じ値） | そのファクターは全馬 z = 0（差がつかない） |
| 値のある馬が 1 頭以下 | そのファクターは全馬 z = 0 |
| オッズ表の誤り（未対応の券種・頭数違い・数値でない・1.0 未満） | `arima-bets` が行番号付きの「入力エラー」でコード 1 |
| 予算が 100 円未満 | `arima-bets` が「入力エラー」でコード 1 |
| 予算が選択肢の点数 × 100 円に足りない | その選択肢だけ「予算不足」と表示し、買い目は示す |
| 出走が 3 頭未満 | 買い目を作れないので「入力エラー」 |

---

## 11. 既知の制約と今後の拡張

| 制約 | 影響 | 拡張案 |
| --- | --- | --- |
| 学習データが少ない（年1レース） | 重みが不安定 | 日経賞・宝塚記念など同系統レースを追加し、レース種別の補正を入れる |
| 勝率がオッズより極端になりやすい | 期待値を過大に見積もる | 市場の確率（オッズから算出）とモデルの確率を混ぜる |
| Harville 公式の偏り | 人気馬の2・3着率を高めに出す | Henery / Stern 方式 |
| `params` は手動 | しきい値が最適とは限らない | `params` も探索対象にする（過学習に注意） |
| 定性情報は外部で点数化 | 再現性が点数化の方法に左右される | LLM に固定のルール（プロンプトと採点表）で点数化させ、結果を CSV に保存する |
| 当日の馬場（内伸び・外伸び） | 枠順の評価が固定 | `gate` の向きを当日の傾向で切り替えるパラメータを追加 |
| 単勝以外のオッズは推定 | 実際のオッズと違うと期待値がずれる | 直前のオッズをオッズ表に入れる（取り込みの自動化は範囲外） |
| 複勝・ワイドの実際のオッズは幅 | 1 つの値では表せない | 幅の下限を入れて控えめに評価する |
| 枠連に未対応 | — | 枠の割り当てを出走表に追加する |
| ケリー基準を買い目ごとに独立に計算 | 同時に当たる・当たらない関係を無視した近似 | 1/4 に抑え、1 点の上限も設けている。厳密にするなら全買い目を同時に最適化する |
