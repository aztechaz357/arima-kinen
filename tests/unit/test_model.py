"""arima/model.py の単体テスト（テスト設計書 UT-M-xx）。"""
from __future__ import annotations

import copy
import json
import math

import pytest

from arima.model import (
    FACTORS, Result, _num, _zscores, estimate_pace, harville_place_probs,
    load_config, load_entries, predict, raw_factors, softmax,
)
from tests.conftest import make_horse, only_weight, valid_rows, write_csv


# ---------------------------------------------------------------- _num

@pytest.mark.parametrize("text, expected", [
    ("3.5", 3.5), (" 12 ", 12.0), ("0", 0.0), ("-1.5", -1.5),
    ("", None), ("   ", None), ("-", None), (None, None),
])
def test_num_converts_or_returns_none(text, expected):
    """UT-M-01 数値文字列は float、空欄・'-'・None は None。"""
    assert _num(text) == expected


def test_num_rejects_non_numeric():
    """UT-M-02 数値でない文字列は ValueError。"""
    with pytest.raises(ValueError):
        _num("abc")


# ---------------------------------------------------------------- load_entries

def test_load_entries_reads_all_columns(tmp_path):
    """UT-M-03 全列を正しい型で読み込む。"""
    rows = valid_rows(3)
    rows[0].update(pedigree_score="0.7", qualitative_score="-1", odds="4.5")
    horses = load_entries(write_csv(tmp_path / "e.csv", rows))
    h = horses[0]
    assert (h.name, h.umaban, h.age, h.carried) == ("テスト01", 1, 4, 58.0)
    assert h.ability_index == 119.0 and h.early_pos == 0.25
    assert h.pedigree_score == 0.7 and h.qualitative_score == -1.0 and h.odds == 4.5
    assert h.finish == 1
    assert horses[1].pedigree_score is None


def test_load_entries_skips_rows_without_name(tmp_path):
    """UT-M-04 馬名が空の行（入力枠の余り行）は読み飛ばす。"""
    rows = valid_rows(3) + [{"name": "", "umaban": 4}, {"name": "  ", "umaban": 5}]
    assert [h.umaban for h in load_entries(write_csv(tmp_path / "e.csv", rows))] == [1, 2, 3]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_load_entries_accepts_bom_and_no_bom(tmp_path, encoding):
    """UT-M-05 BOM 付き（Excel 保存）でも BOM なしでも読める。"""
    horses = load_entries(write_csv(tmp_path / "e.csv", valid_rows(2), encoding=encoding))
    assert horses[0].name == "テスト01"


def test_load_entries_without_finish_column(tmp_path):
    """UT-M-06 finish 列がない出走表では finish は None。"""
    from arima.template import ENTRY_COLUMNS
    horses = load_entries(write_csv(tmp_path / "e.csv", valid_rows(2, False), ENTRY_COLUMNS))
    assert all(h.finish is None for h in horses)


def test_load_entries_rejects_empty(tmp_path):
    """UT-M-07 出走馬が 0 頭なら ValueError。"""
    path = write_csv(tmp_path / "e.csv", [{"name": "", "umaban": 1}])
    with pytest.raises(ValueError, match="1 頭もありません"):
        load_entries(path)


def test_load_entries_rejects_duplicate_umaban(tmp_path):
    """UT-M-08 馬番が重複していれば ValueError。"""
    rows = valid_rows(3)
    rows[2]["umaban"] = 1
    with pytest.raises(ValueError, match="重複"):
        load_entries(write_csv(tmp_path / "e.csv", rows))


# ---------------------------------------------------------------- load_config

def test_load_config_fills_missing_weights_with_zero(tmp_path):
    """UT-M-09 weights にないファクターは重み 0 で補う。"""
    path = tmp_path / "w.json"
    path.write_text(json.dumps({"weights": {"ability": 1.0}, "params": {}}), encoding="utf-8")
    cfg = load_config(path)
    assert cfg["weights"]["ability"] == 1.0
    assert all(cfg["weights"][k] == 0.0 for k in FACTORS if k != "ability")


# ---------------------------------------------------------------- estimate_pace

@pytest.mark.parametrize("n_front, expected", [
    (0, "slow"), (2, "slow"), (3, "middle"), (4, "middle"), (5, "high"), (8, "high"),
])
def test_estimate_pace_by_front_runner_count(params, n_front, expected):
    """UT-M-10 先行馬の頭数でペースが決まる（境界値: 2/3、4/5）。"""
    horses = [make_horse(i + 1, early_pos=0.1) for i in range(n_front)]
    horses += [make_horse(20 + i, early_pos=0.8) for i in range(6)]
    assert estimate_pace(horses, params) == (expected, n_front)


def test_estimate_pace_threshold_is_inclusive_and_ignores_missing(params):
    """UT-M-11 early_pos = 0.25 は先行馬に数える。空欄は数えない。"""
    horses = [make_horse(1, early_pos=0.25), make_horse(2, early_pos=0.26), make_horse(3)]
    assert estimate_pace(horses, params) == ("slow", 1)


# ---------------------------------------------------------------- raw_factors

def test_raw_course(params):
    """UT-M-12 中山適性 = (3着内+1)/(出走+3) + 0.1×min(同系統3着内, 3)。"""
    h = make_horse(1, nakayama_starts=4, nakayama_top3=2, similar_race_top3=1)
    assert raw_factors(h, "middle", params)["course"] == pytest.approx(3 / 7 + 0.1)
    h = make_horse(1, nakayama_starts=4, nakayama_top3=2, similar_race_top3=5)
    assert raw_factors(h, "middle", params)["course"] == pytest.approx(3 / 7 + 0.3)
    h = make_horse(1, nakayama_starts=0, nakayama_top3=0)
    assert raw_factors(h, "middle", params)["course"] == pytest.approx(1 / 3)
    assert raw_factors(make_horse(1, nakayama_starts=3), "middle", params)["course"] is None


@pytest.mark.parametrize("umaban, expected", [
    (1, 0.0), (9, 0.0), (10, -1.0), (12, -(3 ** 1.3)), (16, -(7 ** 1.3)),
])
def test_raw_gate(params, umaban, expected):
    """UT-M-13 馬番 9 までは 0、10 から外ほど減点（境界値 9/10）。"""
    assert raw_factors(make_horse(umaban), "middle", params)["gate"] == pytest.approx(expected)


@pytest.mark.parametrize("early_pos, pace, expected", [
    (0.5, "slow", -0.65), (0.5, "middle", -0.5), (0.5, "high", -0.3),
    (0.05, "middle", -0.05), (0.05, "high", -0.33), (0.1, "high", -0.36), (0.11, "high", -0.066),
])
def test_raw_position(params, early_pos, pace, expected):
    """UT-M-14 位置取り = -early_pos × ペース倍率。ハイペースで 0.1 以下は -0.3。"""
    v = raw_factors(make_horse(1, early_pos=early_pos), pace, params)["position"]
    assert v == pytest.approx(expected)


@pytest.mark.parametrize("weeks, autumn, expected", [
    (6, 2, 0.0), (4, 1, 0.0), (9, 1, 0.0),
    (2, 1, -0.5), (12, 1, -0.24),
    (6, 3, -0.6), (6, 4, -1.2), (2, 3, -1.1),
    (None, 1, 0.0), (6, None, 0.0),
])
def test_raw_rotation(params, weeks, autumn, expected):
    """UT-M-15 ローテ: 中4〜9週は 0、外れると減点、秋3戦目以上も減点。"""
    h = make_horse(1, weeks_since_last=weeks, autumn_starts=autumn)
    assert raw_factors(h, "middle", params)["rotation"] == pytest.approx(expected)


@pytest.mark.parametrize("age, expected", [(3, 0), (5, 0), (6, -1), (8, -3), (None, None)])
def test_raw_age(params, age, expected):
    """UT-M-16 6歳から 1 歳ごとに -1（境界値 5/6）。"""
    assert raw_factors(make_horse(1, age=age), "middle", params)["age"] == expected


def test_raw_passthrough_and_missing(params):
    """UT-M-17 能力・持続力・斤量・騎手・血統・定性の符号と、空欄なら None。"""
    h = make_horse(1, ability_index=110, late_rank_avg=3.5, carried=56,
                   jockey_top3_rate=0.3, pedigree_score=0.8, qualitative_score=-1)
    r = raw_factors(h, "middle", params)
    assert (r["ability"], r["sustain"], r["carried"]) == (110, -3.5, -56)
    assert (r["jockey"], r["pedigree"], r["qualitative"]) == (0.3, 0.8, -1)
    empty = raw_factors(make_horse(1), "middle", params)
    assert all(empty[k] is None for k in FACTORS if k != "gate")


# ---------------------------------------------------------------- _zscores

def test_zscores_standardizes():
    """UT-M-18 平均 0・標準偏差 1 に標準化する（母標準偏差）。"""
    z = _zscores([1.0, 2.0, 3.0])
    assert z == pytest.approx([-math.sqrt(1.5), 0.0, math.sqrt(1.5)])
    assert sum(z) == pytest.approx(0.0)


def test_zscores_missing_is_zero():
    """UT-M-19 空欄は 0。平均と標準偏差は値のある馬だけで計算する。"""
    assert _zscores([1.0, None, 3.0]) == pytest.approx([-1.0, 0.0, 1.0])


@pytest.mark.parametrize("values", [[5.0, 5.0, 5.0], [None, 2.0, None], [None, None], []])
def test_zscores_degenerate_is_all_zero(values):
    """UT-M-20 全馬同じ値・値のある馬が 1 頭以下なら全員 0。"""
    assert _zscores(values) == [0.0] * len(values)


def test_zscores_fixed_scale():
    """UT-M-21 固定の物差しを指定すると標準偏差の代わりにそれで割る。"""
    z = _zscores([-56.0, -58.0, -58.0, -58.0], fixed_scale=2.0)
    assert z[0] == pytest.approx((-56 + 57.5) / 2)


# ---------------------------------------------------------------- softmax / Harville

def test_softmax_basic():
    """UT-M-22 合計 1、順序を保つ、温度が低いほど上位に集中する。"""
    p = softmax([2.0, 1.0, 0.0], 1.0)
    assert sum(p) == pytest.approx(1.0) and p[0] > p[1] > p[2]
    assert softmax([2.0, 1.0, 0.0], 0.5)[0] > p[0]
    assert softmax([3.0, 3.0], 1.0) == pytest.approx([0.5, 0.5])


def test_softmax_is_numerically_stable():
    """UT-M-23 大きなスコアでもオーバーフローしない。"""
    assert softmax([1000.0, 1000.0, 999.0], 0.1)[0] == pytest.approx(softmax([1.0, 1.0, 0.0], 0.1)[0])


def test_harville_known_values():
    """UT-M-24 手計算した値と一致する（3頭: 勝率 0.5/0.3/0.2）。"""
    top2, top3 = harville_place_probs([0.5, 0.3, 0.2])
    assert top2[0] == pytest.approx(0.5 + 0.3 * 0.5 / 0.7 + 0.2 * 0.5 / 0.8)
    assert top3 == pytest.approx([1.0, 1.0, 1.0])


@pytest.mark.parametrize("n", [3, 8, 16])
def test_harville_invariants(n):
    """UT-M-25 連対率の合計 = 2、複勝率の合計 = 3、勝率 ≤ 連対率 ≤ 複勝率。"""
    win = softmax([math.sin(i) * 2 for i in range(n)], 1.0)
    top2, top3 = harville_place_probs(win)
    assert sum(top2) == pytest.approx(2.0) and sum(top3) == pytest.approx(3.0)
    for w, t2, t3 in zip(win, top2, top3):
        assert w <= t2 + 1e-12 and t2 <= t3 + 1e-12


def test_harville_uniform():
    """UT-M-26 全馬同じ勝率なら連対率 2/n、複勝率 3/n。"""
    top2, top3 = harville_place_probs([1 / 16] * 16)
    assert top2 == pytest.approx([2 / 16] * 16) and top3 == pytest.approx([3 / 16] * 16)


def test_harville_handles_certain_winner():
    """UT-M-27 勝率 1.0 の馬がいても 0 除算にならない。"""
    win = softmax([0.0, -2000.0, -2000.0, -2000.0], 1.0)
    assert win[0] == 1.0
    top2, top3 = harville_place_probs(win)
    assert top2[0] == pytest.approx(1.0) and top3[0] == pytest.approx(1.0)
    assert sum(top3) == pytest.approx(3.0)


# ---------------------------------------------------------------- predict

def _horses(n=8):
    """全ファクターに値がある n 頭。"""
    return [make_horse(i, age=3 + i % 4, carried=56 if i % 4 == 0 else 58,
                       ability_index=120 - i, nakayama_starts=4, nakayama_top3=i % 4,
                       similar_race_top3=i % 2, early_pos=i / (n + 1), late_rank_avg=i,
                       weeks_since_last=3 + i, autumn_starts=1 + i % 3,
                       jockey_top3_rate=0.1 + i / 50, pedigree_score=i % 3, qualitative_score=i % 2)
            for i in range(1, n + 1)]


def test_predict_score_is_sum_of_contributions(cfg):
    """UT-M-28 スコア = ファクター別寄与の合計。寄与 = 重み × z 値。"""
    pred = predict(_horses(), cfg)
    for r in pred.results:
        assert r.score == pytest.approx(sum(r.contrib.values()))
        assert set(r.contrib) == set(FACTORS)


def test_predict_sorted_and_probabilities_consistent(cfg):
    """UT-M-29 スコア順に並び、勝率も同じ順、勝率の合計は 1。"""
    res = predict(_horses(), cfg).results
    assert [r.score for r in res] == sorted((r.score for r in res), reverse=True)
    assert [r.win for r in res] == sorted((r.win for r in res), reverse=True)
    assert sum(r.win for r in res) == pytest.approx(1.0)


def test_predict_is_deterministic(cfg):
    """UT-M-30 同じ入力なら何度実行しても同じ結果。"""
    a = [(r.horse.umaban, r.score, r.win, r.top3) for r in predict(_horses(), cfg).results]
    b = [(r.horse.umaban, r.score, r.win, r.top3) for r in predict(_horses(), cfg).results]
    assert a == b


def test_predict_ties_broken_by_umaban(cfg):
    """UT-M-31 スコアが同じなら馬番の小さい順。"""
    horses = [make_horse(u, ability_index=100) for u in (5, 2, 8)]
    res = predict(horses, only_weight(cfg, "ability")).results
    assert [r.horse.umaban for r in res] == [2, 5, 8]


def test_predict_zero_weight_has_no_effect(cfg):
    """UT-M-32 重み 0 のファクターはスコアに影響しない。"""
    c = only_weight(cfg, "ability")
    h1 = [make_horse(1, ability_index=100, late_rank_avg=1), make_horse(2, ability_index=90, late_rank_avg=9)]
    h2 = [make_horse(1, ability_index=100, late_rank_avg=9), make_horse(2, ability_index=90, late_rank_avg=1)]
    assert [r.score for r in predict(h1, c).results] == [r.score for r in predict(h2, c).results]


def test_predict_single_factor_orders_by_that_factor(cfg):
    """UT-M-33 能力だけに重みがあれば、能力指数の高い順になる。"""
    horses = [make_horse(u, ability_index=a) for u, a in [(1, 100), (2, 115), (3, 108)]]
    res = predict(horses, only_weight(cfg, "ability")).results
    assert [r.horse.umaban for r in res] == [2, 3, 1]


def test_predict_outer_gate_is_penalized(cfg):
    """UT-M-34 他の条件が同じなら外枠（10番以降）ほど下になる。"""
    horses = [make_horse(u) for u in range(1, 17)]
    res = predict(horses, only_weight(cfg, "gate")).results
    assert [r.horse.umaban for r in res] == list(range(1, 17))
    inner = {r.contrib["gate"] for r in res if r.horse.umaban <= 9}
    assert len(inner) == 1 and inner.pop() > 0  # 1〜9番は同じ評価


def test_predict_pace_changes_position_value(cfg):
    """UT-M-35 先行馬が多いとハイペース判定になり、逃げ馬の位置取り評価が下がる。"""
    c = only_weight(cfg, "position")
    slow = [make_horse(1, early_pos=0.05)] + [make_horse(u, early_pos=0.7) for u in range(2, 8)]
    high = [make_horse(1, early_pos=0.05)] + [make_horse(u, early_pos=0.2) for u in range(2, 6)] \
        + [make_horse(u, early_pos=0.7) for u in range(6, 8)]
    ps, ph = predict(slow, c), predict(high, c)
    assert ps.pace == "slow" and ph.pace == "high"
    leader_slow = next(r for r in ps.results if r.horse.umaban == 1)
    leader_high = next(r for r in ph.results if r.horse.umaban == 1)
    assert ps.results[0].horse.umaban == 1
    assert leader_high.contrib["position"] < leader_slow.contrib["position"]


def test_predict_does_not_modify_config(cfg):
    """UT-M-36 予想しても設定（cfg）は変わらない。"""
    before = copy.deepcopy(cfg)
    predict(_horses(), cfg)
    assert cfg == before


def test_result_expected_value():
    """UT-M-37 期待値 = 勝率 × 単勝オッズ。オッズなしは None。"""
    r = Result(make_horse(1, odds=10.0), 0.0, {}, 0.15, 0.3, 0.4)
    assert r.ev == pytest.approx(1.5)
    assert Result(make_horse(1), 0.0, {}, 0.15, 0.3, 0.4).ev is None
