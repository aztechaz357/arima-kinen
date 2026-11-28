"""arima/backtest.py の単体テスト（テスト設計書 UT-B-xx）。"""
from __future__ import annotations

import copy
import math

import pytest

from arima.backtest import Race, evaluate, load_races, objective, top3_loglik, tune, win_probs
from arima.model import FACTORS, softmax
from tests.conftest import valid_rows, write_csv


def make_race(ability_z: list[float], finish: list[int], name: str = "r") -> Race:
    z = {k: [0.0] * len(finish) for k in FACTORS}
    z["ability"] = list(ability_z)
    return Race(name, z, list(finish))


def weights(**kw) -> dict:
    w = {k: 0.0 for k in FACTORS}
    w.update(kw)
    return w


def ordered_race(n: int = 8, name: str = "r") -> Race:
    """能力の z 値どおりに決着したレース（1番が最強で1着）。"""
    return make_race([float(n - i) for i in range(n)], list(range(1, n + 1)), name)


# ---------------------------------------------------------------- win_probs / top3_loglik

def test_win_probs_matches_softmax():
    """UT-B-01 勝率 = softmax(Σ 重み × z / 温度)。"""
    race = make_race([1.0, 0.0, -1.0], [1, 2, 3])
    assert win_probs(race, weights(ability=2.0), 0.5) == pytest.approx(softmax([2.0, 0.0, -2.0], 0.5))


def test_top3_loglik_uniform():
    """UT-B-02 全馬同じ評価なら log(1/16)+log(1/15)+log(1/14)。"""
    race = make_race([0.0] * 16, list(range(1, 17)))
    expected = math.log(1 / 16) + math.log(1 / 15) + math.log(1 / 14)
    assert top3_loglik(race, weights(ability=1.0), 1.0) == pytest.approx(expected)


def test_top3_loglik_manual():
    """UT-B-03 Plackett-Luce で手計算した値と一致する（着順と出走順が違う場合）。"""
    race = make_race([1.0, 0.0, -1.0], [2, 1, 3])
    p = softmax([1.0, 0.0, -1.0], 1.0)
    expected = math.log(p[1]) + math.log(p[0] / (1 - p[1])) + math.log(p[2] / (1 - p[1] - p[0]))
    assert top3_loglik(race, weights(ability=1.0), 1.0) == pytest.approx(expected)


def test_top3_loglik_better_model_scores_higher():
    """UT-B-04 着順どおりに評価するモデルほど対数尤度が高い。"""
    race = ordered_race()
    assert top3_loglik(race, weights(ability=1.0), 1.0) > top3_loglik(race, weights(ability=0.0), 1.0)
    assert top3_loglik(race, weights(ability=0.0), 1.0) > top3_loglik(race, weights(ability=-1.0), 1.0)


# ---------------------------------------------------------------- objective

def test_objective_l2_penalty():
    """UT-B-05 正則化 = l2 × Σ(重み − 初期重み)²。初期重みのままなら罰則 0。"""
    races = [ordered_race()]
    base = weights(ability=1.0)
    moved = weights(ability=2.0, course=0.5)
    assert objective(races, base, 1.0, base, 0.7) == pytest.approx(objective(races, base, 1.0, base, 0.0))
    diff = objective(races, moved, 1.0, base, 0.0) - objective(races, moved, 1.0, base, 0.7)
    assert diff == pytest.approx(0.7 * (1.0 ** 2 + 0.5 ** 2))


def test_objective_is_mean_over_races():
    """UT-B-06 対数尤度はレース数で平均する。"""
    r = ordered_race()
    w = weights(ability=1.0)
    assert objective([r, r, r], w, 1.0, w, 0.0) == pytest.approx(objective([r], w, 1.0, w, 0.0))


# ---------------------------------------------------------------- tune

@pytest.fixture
def zero_cfg(cfg):
    c = copy.deepcopy(cfg)
    c["weights"] = weights()
    return c


def test_tune_learns_predictive_factor(zero_cfg):
    """UT-B-07 着順を説明するファクターの重みが上がり、目的関数が改善する。"""
    races = [ordered_race(8, f"r{i}") for i in range(4)]
    tuned = tune(races, zero_cfg, l2=0.0)
    assert tuned["weights"]["ability"] > 0
    before = objective(races, zero_cfg["weights"], zero_cfg["params"]["temperature"], zero_cfg["weights"], 0.0)
    after = objective(races, tuned["weights"], tuned["params"]["temperature"], zero_cfg["weights"], 0.0)
    assert after > before


def test_tune_keeps_weights_non_negative(zero_cfg):
    """UT-B-08 逆向きに効くファクターでも重みは 0 未満にならない。"""
    races = [make_race([float(i) for i in range(8)], list(range(1, 9)), f"r{i}") for i in range(3)]
    tuned = tune(races, zero_cfg, l2=0.0)
    assert all(v >= 0 for v in tuned["weights"].values())
    assert tuned["weights"]["ability"] == 0


def test_tune_is_deterministic_and_pure(cfg):
    """UT-B-09 何度実行しても同じ結果になり、入力の設定を書き換えない。"""
    races = [ordered_race(8, f"r{i}") for i in range(3)]
    before = copy.deepcopy(cfg)
    assert tune(races, cfg, l2=0.3) == tune(races, cfg, l2=0.3)
    assert cfg == before


def test_tune_strong_l2_stays_near_base(cfg):
    """UT-B-10 正則化が強いほど初期の重みから動かない。"""
    races = [ordered_race(8, f"r{i}") for i in range(3)]
    dist = lambda t: sum((t["weights"][k] - cfg["weights"][k]) ** 2 for k in FACTORS)  # noqa: E731
    assert dist(tune(races, cfg, l2=100.0)) <= dist(tune(races, cfg, l2=0.0))


# ---------------------------------------------------------------- evaluate

def test_evaluate_metrics():
    """UT-B-11 ◎の着順・勝ち馬の予想順位・5頭BOX的中を正しく判定する。"""
    race = make_race([5, 4, 3, 2, 1, 0], [3, 1, 2, 4, 5, 6])
    e = evaluate(race, weights(ability=1.0), 1.0)
    assert e["honmei_finish"] == 3
    assert e["winner_rank"] == 2
    assert e["box5_hit"] is True
    assert 0 < e["honmei_top3_prob"] <= 1


def test_evaluate_box5_miss():
    """UT-B-12 3着内の馬が予想6番手以下なら5頭BOXは不的中。"""
    race = make_race([5, 4, 3, 2, 1, 0], [1, 2, 4, 5, 6, 3])
    assert evaluate(race, weights(ability=1.0), 1.0)["box5_hit"] is False


# ---------------------------------------------------------------- load_races

def test_load_races_skips_unfilled_files(tmp_path, params, capsys):
    """UT-B-13 着順のない CSV・未入力の枠・1着のいない CSV は除外する。"""
    write_csv(tmp_path / "a_2020.csv", valid_rows(6))
    write_csv(tmp_path / "b_2021.csv", valid_rows(6, with_finish=False))
    write_csv(tmp_path / "c_2022.csv", [{"name": "", "umaban": i} for i in range(1, 17)])
    no_winner = valid_rows(6)
    no_winner[0]["finish"] = ""
    write_csv(tmp_path / "d_2023.csv", no_winner)
    races = load_races(tmp_path, params)
    assert [r.name for r in races] == ["a_2020"]
    out = capsys.readouterr().out
    assert "b_2021.csv" in out and "c_2022.csv" in out and "1着の馬がいない" in out


def test_load_races_precomputes_zscores(tmp_path, params):
    """UT-B-14 Race には全ファクターの z 値と、着順（空欄は 99）が入る。"""
    rows = valid_rows(6)
    rows[5]["finish"] = ""
    race = load_races(write_csv(tmp_path / "x" / "r.csv", rows).parent, params)[0]
    assert set(race.z) == set(FACTORS) and all(len(v) == 6 for v in race.z.values())
    assert race.finish == [1, 2, 3, 4, 5, 99]


def test_load_races_without_data_exits(tmp_path, params):
    """UT-B-15 使えるレースが 1 つもなければ説明付きで終了する。"""
    write_csv(tmp_path / "e.csv", [{"name": "", "umaban": 1}])
    with pytest.raises(SystemExit, match="入力済みの CSV がまだありません"):
        load_races(tmp_path, params)
