"""テスト共通のフィクスチャとヘルパー。"""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest

from arima.model import FACTORS, Horse
from arima.template import HISTORY_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "weights.json"
SAMPLE_DIR = ROOT / "data" / "sample"


@pytest.fixture
def cfg() -> dict:
    """リポジトリの weights.json（テストごとに独立したコピー）。"""
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def params(cfg) -> dict:
    return cfg["params"]


def make_horse(umaban: int, **kw) -> Horse:
    return Horse(name=kw.pop("name", f"馬{umaban:02d}"), umaban=umaban, **kw)


def only_weight(cfg: dict, factor: str, value: float = 1.0) -> dict:
    """指定したファクターだけ重みを持つ設定を返す。"""
    c = copy.deepcopy(cfg)
    c["weights"] = {k: 0.0 for k in FACTORS}
    c["weights"][factor] = value
    return c


def write_csv(path: Path, rows: list[dict], columns: list[str] = HISTORY_COLUMNS,
              encoding: str = "utf-8-sig") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding=encoding, newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def valid_rows(n: int = 8, with_finish: bool = True) -> list[dict]:
    """全列が妥当な値で埋まった n 頭分の行。1番が最も強く、着順も馬番どおり。"""
    rows = []
    for i in range(1, n + 1):
        r = {
            "name": f"テスト{i:02d}", "umaban": i, "age": 4, "carried": 58, "jockey": "J",
            "ability_index": 120 - i, "nakayama_starts": 4, "nakayama_top3": max(0, 4 - i // 3),
            "similar_race_top3": 0, "early_pos": round(i / (n + 1), 2), "late_rank_avg": i,
            "weeks_since_last": 6, "autumn_starts": 2, "jockey_top3_rate": 0.3,
            "pedigree_score": "", "qualitative_score": "", "odds": "",
        }
        if with_finish:
            r["finish"] = i
        rows.append(r)
    return rows
