"""有馬記念（中山芝2500m）向け 重み付きスコアモデル。

外部ライブラリなし（標準ライブラリのみ）。同じ入力なら必ず同じ出力になる決定論的モデル。

流れ:
  1. CSV の各馬データから、ファクターごとの「生の値」を計算する（大きいほど有利）
  2. 出走馬の中で z 値に標準化する（欠損は 0 = 平均扱い）
  3. 重みを掛けて合計 → 総合スコア
  4. softmax で勝率、Harville 公式で 2着内・3着内率を厳密計算
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

FACTORS = [
    "ability", "course", "gate", "position", "sustain",
    "rotation", "age", "carried", "jockey", "pedigree", "qualitative",
]

FACTOR_LABELS = {
    "ability": "能力",
    "course": "中山適性",
    "gate": "枠順",
    "position": "位置取り",
    "sustain": "持続力",
    "rotation": "ローテ",
    "age": "年齢",
    "carried": "斤量",
    "jockey": "騎手",
    "pedigree": "血統",
    "qualitative": "定性",
}


# ---------------------------------------------------------------- 入力

def _num(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    if value == "" or value == "-":
        return None
    return float(value)


@dataclass
class Horse:
    name: str
    umaban: int
    age: int | None = None
    carried: float | None = None
    jockey: str = ""
    ability_index: float | None = None
    nakayama_starts: float | None = None
    nakayama_top3: float | None = None
    similar_race_top3: float | None = None
    early_pos: float | None = None
    late_rank_avg: float | None = None
    weeks_since_last: float | None = None
    autumn_starts: float | None = None
    jockey_top3_rate: float | None = None
    pedigree_score: float | None = None
    qualitative_score: float | None = None
    odds: float | None = None
    finish: int | None = None
    raw: dict[str, float | None] = field(default_factory=dict)


def load_entries(path: str | Path) -> list[Horse]:
    horses: list[Horse] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not (row.get("name") or "").strip():
                continue
            fin = _num(row.get("finish"))
            age = _num(row.get("age"))
            horses.append(Horse(
                name=row["name"].strip(),
                umaban=int(float(row["umaban"])),
                age=int(age) if age is not None else None,
                carried=_num(row.get("carried")),
                jockey=(row.get("jockey") or "").strip(),
                ability_index=_num(row.get("ability_index")),
                nakayama_starts=_num(row.get("nakayama_starts")),
                nakayama_top3=_num(row.get("nakayama_top3")),
                similar_race_top3=_num(row.get("similar_race_top3")),
                early_pos=_num(row.get("early_pos")),
                late_rank_avg=_num(row.get("late_rank_avg")),
                weeks_since_last=_num(row.get("weeks_since_last")),
                autumn_starts=_num(row.get("autumn_starts")),
                jockey_top3_rate=_num(row.get("jockey_top3_rate")),
                pedigree_score=_num(row.get("pedigree_score")),
                qualitative_score=_num(row.get("qualitative_score")),
                odds=_num(row.get("odds")),
                finish=int(fin) if fin is not None else None,
            ))
    if not horses:
        raise ValueError(f"{path}: 出走馬が 1 頭もありません")
    nums = [h.umaban for h in horses]
    if len(set(nums)) != len(nums):
        raise ValueError(f"{path}: 馬番が重複しています")
    return horses


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    for k in FACTORS:
        cfg["weights"].setdefault(k, 0.0)
    return cfg


# ---------------------------------------------------------------- 展開推定

def estimate_pace(horses: list[Horse], p: dict) -> tuple[str, int]:
    """テン(序盤位置)が前の馬の頭数からペースを決める。"""
    n_front = sum(1 for h in horses
                  if h.early_pos is not None and h.early_pos <= p["front_threshold"])
    if n_front >= p["high_pace_front_count"]:
        return "high", n_front
    if n_front <= p["slow_pace_front_count"]:
        return "slow", n_front
    return "middle", n_front


# ---------------------------------------------------------------- 生の値（大きいほど有利）

def raw_factors(h: Horse, pace: str, p: dict) -> dict[str, float | None]:
    r: dict[str, float | None] = {}

    r["ability"] = h.ability_index

    # 中山適性: 中山での3着内率（出走少ない馬は平均寄りに縮める）+ 同条件好走ボーナス
    if h.nakayama_starts is not None and h.nakayama_top3 is not None:
        rate = (h.nakayama_top3 + 1.0) / (h.nakayama_starts + 3.0)
        bonus = p["similar_race_bonus"] * min(h.similar_race_top3 or 0.0, 3.0)
        r["course"] = rate + bonus
    else:
        r["course"] = None

    # 枠順: 外の馬番ほど距離ロス
    r["gate"] = -max(0, h.umaban - p["gate_penalty_from"] + 1) ** p["gate_penalty_power"]

    # 位置取り: 前ほど有利。ペースで効き方を変える。ハイペースのハナ争いは減点
    if h.early_pos is not None:
        v = -h.early_pos * p["pace_position_mult"][pace]
        if pace == "high" and h.early_pos <= 0.1:
            v -= p["high_pace_leader_penalty"]
        r["position"] = v
    else:
        r["position"] = None

    # 持続力: 直近の上がり順位平均（小さいほど良い）
    r["sustain"] = -h.late_rank_avg if h.late_rank_avg is not None else None

    # ローテ: 中4〜9週が理想。外れるほど減点。秋3戦目以上は追加減点
    if h.weeks_since_last is not None or h.autumn_starts is not None:
        v = 0.0
        w = h.weeks_since_last
        if w is not None:
            if w < p["ideal_weeks_min"]:
                v -= 0.25 * (p["ideal_weeks_min"] - w)
            elif w > p["ideal_weeks_max"]:
                v -= 0.08 * (w - p["ideal_weeks_max"])
        if h.autumn_starts is not None and h.autumn_starts >= 3:
            v -= p["autumn_third_start_penalty"] * (h.autumn_starts - 2)
        r["rotation"] = v
    else:
        r["rotation"] = None

    # 年齢: 6歳以上を減点
    r["age"] = -max(0, h.age - p["age_penalty_from"] + 1) if h.age is not None else None

    # 斤量: 軽いほど有利
    r["carried"] = -h.carried if h.carried is not None else None

    r["jockey"] = h.jockey_top3_rate
    r["pedigree"] = h.pedigree_score
    r["qualitative"] = h.qualitative_score
    return r


# 値の種類が少ないファクター（斤量はほぼ全馬58kg等）は、標準偏差で割ると
# 1頭だけ違う馬の値が極端になるので、固定の物差しで割る。
FIXED_SCALE = {
    "carried": 2.0,  # 2kg 軽い = +1
    "age": 1.0,      # 1歳ぶん減点 = -1
}


def _zscores(values: list[float | None], fixed_scale: float | None = None) -> list[float]:
    present = [v for v in values if v is not None]
    if len(present) < 2:
        return [0.0] * len(values)
    mean = sum(present) / len(present)
    var = sum((v - mean) ** 2 for v in present) / len(present)
    sd = fixed_scale if fixed_scale is not None else math.sqrt(var)
    if sd < 1e-12:
        return [0.0] * len(values)
    return [0.0 if v is None else (v - mean) / sd for v in values]


# ---------------------------------------------------------------- 確率

def softmax(scores: list[float], temperature: float) -> list[float]:
    m = max(scores)
    ex = [math.exp((s - m) / temperature) for s in scores]
    t = sum(ex)
    return [e / t for e in ex]


def harville_place_probs(win: list[float]) -> tuple[list[float], list[float]]:
    """Harville 公式で各馬の 2着内率・3着内率を厳密計算する。"""
    # 勝率 1.0 の馬がいると (1 - p) で 0 除算になるので、ごく小さい下限を付けて正規化し直す
    # （1e-12 だと 1 - p の桁落ちで誤差が 1e-5 程度出るため 1e-9）
    floored = [max(p, 1e-9) for p in win]
    total = sum(floored)
    win = [p / total for p in floored]
    n = len(win)
    top2 = [0.0] * n
    top3 = [0.0] * n
    for a, b in itertools.permutations(range(n), 2):
        pa = win[a]
        pab = pa * win[b] / (1.0 - pa)
        top2[a] += pab
        top2[b] += pab
        rest = 1.0 - pa - win[b]
        for c in range(n):
            if c == a or c == b or rest <= 0:
                continue
            pabc = pab * win[c] / rest
            top3[a] += pabc
            top3[b] += pabc
            top3[c] += pabc
    return top2, top3


# ---------------------------------------------------------------- 本体

@dataclass
class Result:
    horse: Horse
    score: float
    contrib: dict[str, float]
    win: float
    top2: float
    top3: float

    @property
    def ev(self) -> float | None:
        return self.win * self.horse.odds if self.horse.odds else None


@dataclass
class Prediction:
    pace: str
    n_front: int
    results: list[Result]  # スコア順


def factor_zscores(horses: list[Horse], p: dict) -> tuple[str, int, dict[str, list[float]]]:
    """重みに依存しない部分（展開推定と標準化）。バックテストの高速化のため分離。"""
    pace, n_front = estimate_pace(horses, p)
    for h in horses:
        h.raw = raw_factors(h, pace, p)
    z = {k: _zscores([h.raw[k] for h in horses], FIXED_SCALE.get(k)) for k in FACTORS}
    return pace, n_front, z


def predict(horses: list[Horse], cfg: dict) -> Prediction:
    p, w = cfg["params"], cfg["weights"]
    pace, n_front, z = factor_zscores(horses, p)
    scores, contribs = [], []
    for i, _ in enumerate(horses):
        c = {k: w[k] * z[k][i] for k in FACTORS}
        contribs.append(c)
        scores.append(sum(c.values()))

    win = softmax(scores, p["temperature"])
    top2, top3 = harville_place_probs(win)
    results = [Result(h, scores[i], contribs[i], win[i], top2[i], top3[i])
               for i, h in enumerate(horses)]
    results.sort(key=lambda r: (-r.score, r.horse.umaban))
    return Prediction(pace, n_front, results)
