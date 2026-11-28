"""arima/bets.py の単体テスト（テスト設計書 UT-BT-xx）。"""
from __future__ import annotations

import itertools
import math

import pytest

from arima.bets import (
    BET_TYPES, TAKEOUT, UNIT, Bet, BetBook, Odds, Ticket, ValueRule, allocate, bet_tables,
    build_plans, estimate_odds, evaluate, hits, load_odds_table, order_probs, place_slots,
    plan_balance, plan_longshot, plan_safe, plan_skip, plan_value, split_stakes,
)
from arima.model import Prediction, Result, harville_place_probs, softmax
from tests.conftest import make_horse


def make_pred(wins: list[float], odds: list[float] | None = None) -> Prediction:
    """勝率の高い順に馬番 1, 2, 3... と並んだ予想。"""
    top2, top3 = harville_place_probs(wins)
    results = [Result(make_horse(i + 1, odds=(odds[i] if odds else None)), -i, {}, w, t2, t3)
               for i, (w, t2, t3) in enumerate(zip(wins, top2, top3))]
    return Prediction("middle", 0, results)


def wins_of(n: int) -> list[float]:
    return softmax([-0.3 * i for i in range(n)], 1.0)


def fair_odds(wins: list[float]) -> list[float]:
    """控除率 20% を引いた、モデルどおりの単勝オッズ。"""
    return [round(0.8 / w, 1) for w in wins]


# ---------------------------------------------------------------- Bet / hits

def test_bet_normalizes_unordered_and_keeps_order():
    """UT-BT-01 順序のない券種は馬番を昇順に、馬単・三連単は順序どおり。表記も券種に合わせる。"""
    assert Bet.of("馬連", 7, 3).horses == (3, 7)
    assert Bet.of("三連複", 9, 1, 5).key == "三連複 1-5-9"
    assert Bet.of("馬単", 7, 3).horses == (7, 3)
    assert Bet.of("三連単", 9, 1, 5).key == "三連単 9→1→5"


@pytest.mark.parametrize("bet_type, horses", [
    ("馬連", (3,)), ("三連複", (1, 2)), ("馬連", (3, 3)), ("単勝", (1, 2)), ("枠連", (1, 2)),
])
def test_bet_rejects_invalid(bet_type, horses):
    """UT-BT-02 頭数違い・同じ馬の重複・未対応の券種は ValueError。"""
    with pytest.raises(ValueError):
        Bet.of(bet_type, *horses)


@pytest.mark.parametrize("n, slots", [(4, 0), (5, 2), (7, 2), (8, 3), (16, 3)])
def test_place_slots(n, slots):
    """UT-BT-03 複勝は 8頭以上で3着まで、5〜7頭で2着まで、4頭以下は発売なし（境界値 4/5、7/8）。"""
    assert place_slots(n) == slots


@pytest.mark.parametrize("bet, n, expected", [
    (Bet.of("単勝", 3), 16, True), (Bet.of("単勝", 5), 16, False),
    (Bet.of("複勝", 7), 16, True), (Bet.of("複勝", 7), 6, False), (Bet.of("複勝", 5), 6, True),
    (Bet.of("馬連", 5, 3), 16, True), (Bet.of("馬連", 3, 7), 16, False),
    (Bet.of("ワイド", 3, 7), 16, True), (Bet.of("ワイド", 3, 9), 16, False),
    (Bet.of("馬単", 3, 5), 16, True), (Bet.of("馬単", 5, 3), 16, False),
    (Bet.of("三連複", 7, 5, 3), 16, True), (Bet.of("三連複", 3, 5, 9), 16, False),
    (Bet.of("三連単", 3, 5, 7), 16, True), (Bet.of("三連単", 3, 7, 5), 16, False),
])
def test_hits(bet, n, expected):
    """UT-BT-04 着順 3→5→7 のときの各券種の当たり判定。"""
    assert hits(bet, (3, 5, 7), n) is expected


# ---------------------------------------------------------------- 確率

def test_order_probs_complete_and_consistent_with_model():
    """UT-BT-05 1〜3着の並びは n(n-1)(n-2) 通りで合計 1。1着の確率は勝率と一致する。"""
    w = wins_of(8)
    orders = order_probs(list(range(1, 9)), w)
    assert len(orders) == 8 * 7 * 6
    assert sum(orders.values()) == pytest.approx(1.0)
    first = [sum(p for o, p in orders.items() if o[0] == u) for u in range(1, 9)]
    assert first == pytest.approx(w)


@pytest.mark.parametrize("n", [6, 10])
def test_bet_tables_sums(n):
    """UT-BT-06 券種ごとの確率の合計: 単勝・馬連・馬単・三連複・三連単は 1、ワイドは 3、複勝は当たり枠の数。"""
    t = bet_tables(order_probs(list(range(1, n + 1)), wins_of(n)), n)
    for k in ("単勝", "馬連", "馬単", "三連複", "三連単"):
        assert sum(t[k].values()) == pytest.approx(1.0), k
    assert sum(t["ワイド"].values()) == pytest.approx(3.0)
    assert sum(t["複勝"].values()) == pytest.approx(place_slots(n))


def test_bet_tables_match_enumeration():
    """UT-BT-07 表の確率 = 当たりになる着順の確率の合計（全券種・全買い目で一致）。"""
    n = 6
    orders = order_probs(list(range(1, n + 1)), wins_of(n))
    t = bet_tables(orders, n)
    for bet_type in BET_TYPES:
        size = {"単勝": 1, "複勝": 1, "馬連": 2, "ワイド": 2, "馬単": 2, "三連複": 3, "三連単": 3}[bet_type]
        gen = itertools.permutations if bet_type in ("馬単", "三連単") else itertools.combinations
        for hs in gen(range(1, n + 1), size):
            bet = Bet.of(bet_type, *hs)
            enum = sum(p for o, p in orders.items() if hits(bet, o, n))
            assert t[bet_type].get(bet.horses, 0.0) == pytest.approx(enum), bet.key


def test_bet_tables_place_matches_harville():
    """UT-BT-08 複勝・連対の確率が model.harville_place_probs と一致する。"""
    w = wins_of(9)
    t = bet_tables(order_probs(list(range(1, 10)), w), 9)
    top2, top3 = harville_place_probs(w)
    assert [t["複勝"][(u,)] for u in range(1, 10)] == pytest.approx(top3)
    second = [sum(p for (a, b), p in t["馬単"].items() if u in (a, b)) for u in range(1, 10)]
    assert second == pytest.approx(top2)


# ---------------------------------------------------------------- オッズ

@pytest.mark.parametrize("prob, bet_type, expected", [
    (0.5, "単勝", 1.6), (0.1, "馬連", 7.7), (0.01, "三連単", 72.5), (0.33, "三連複", 2.2), (0.95, "複勝", 1.0),
])
def test_estimate_odds(prob, bet_type, expected):
    """UT-BT-09 推定オッズ = (1 − 控除率) ÷ 市場の確率。0.1 未満切り捨て、最低 1.0。"""
    assert estimate_odds(prob, bet_type) == pytest.approx(expected)
    assert TAKEOUT["三連単"] == 0.275


def test_load_odds_table(tmp_path):
    """UT-BT-10 オッズ表を読み、区切り（- → >）と馬番の順序を券種に合わせてそろえる。空行は無視。"""
    path = tmp_path / "o.csv"
    path.write_text("type,combo,odds\n馬連,7-3,12.5\n三連単,3→7→1,250\n馬単,7>3,30\n,,\n複勝,5,1.8\n",
                    encoding="utf-8-sig")
    assert load_odds_table(path) == {"馬連 3-7": 12.5, "三連単 3→7→1": 250.0, "馬単 7→3": 30.0, "複勝 5": 1.8}


@pytest.mark.parametrize("line, message", [
    ("枠連,1-2,10", "券種が不正"),
    ("馬連,3,10", "2 頭"),
    ("馬連,3-7,abc", "3行目"),
    ("馬連,3-7,0.9", "1.0 以上"),
])
def test_load_odds_table_errors(tmp_path, line, message):
    """UT-BT-11 オッズ表の誤りは行番号付きの ValueError。"""
    path = tmp_path / "o.csv"
    path.write_text(f"type,combo,odds\n単勝,1,2.0\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_odds_table(path)


def test_odds_priority():
    """UT-BT-12 オッズの優先順位: オッズ表 > 単勝オッズ > 推定。オッズがなければ None。"""
    w = wins_of(8)
    book = BetBook(make_pred(w, fair_odds(w)), {"馬連 1-2": 9.9})
    assert book.odds(Bet.of("馬連", 2, 1)) == Odds(9.9, "実際")
    assert book.odds(Bet.of("単勝", 3)) == Odds(fair_odds(w)[2], "実際")
    assert book.odds(Bet.of("ワイド", 1, 2)).source == "推定"
    assert book.odds_mode == "table"
    assert BetBook(make_pred(w, fair_odds(w))).odds_mode == "estimated"
    no_odds = BetBook(make_pred(w))
    assert no_odds.odds_mode == "none" and no_odds.odds(Bet.of("馬連", 1, 2)) is None


def test_estimated_odds_near_fair_when_market_agrees():
    """UT-BT-13 市場がモデルと同じ見立てなら、推定オッズでの期待値 ≈ 1 − 控除率。"""
    w = wins_of(10)
    book = BetBook(make_pred(w, fair_odds(w)))
    for bet in (Bet.of("馬連", 1, 2), Bet.of("三連複", 1, 2, 3), Bet.of("三連単", 1, 2, 3)):
        ev = book.ticket(bet).ev
        assert ev == pytest.approx(1 - TAKEOUT[bet.type], abs=0.03), bet.key


def test_book_requires_three_horses():
    """UT-BT-14 3 頭未満では買い目を作れない。"""
    with pytest.raises(ValueError, match="3 頭以上"):
        BetBook(make_pred([0.6, 0.4]))


# ---------------------------------------------------------------- 配分

@pytest.mark.parametrize("weights, budget", [
    ([1, 1, 1], 1000), ([5, 1], 1000), ([0.3, 0.2, 0.1, 0.4], 10050), ([1] * 10, 1000),
])
def test_allocate_invariants(weights, budget):
    """UT-BT-15 配分は 100 円単位・各 100 円以上・予算以内で、予算を使い切る（100 円未満の端数を除く）。"""
    stakes = allocate(weights, budget)
    assert all(s % UNIT == 0 and s >= UNIT for s in stakes)
    assert sum(stakes) == budget // UNIT * UNIT


def test_allocate_proportional_and_insufficient():
    """UT-BT-16 重みが大きいほど多く配分。予算が点数 × 100 円に足りなければ None。"""
    a = allocate([3, 1], 4000)
    assert a[0] > a[1]
    assert allocate([1, 1, 1], 200) is None
    assert allocate([], 1000) is None


def test_split_stakes_equalizes_payout():
    """UT-BT-17 オッズがあれば、どれが当たっても払戻がほぼ同じになる配分。なければ均等。"""
    ts = [Ticket(Bet.of("単勝", i + 1), 0, 0.1, Odds(o, "実際")) for i, o in enumerate([2.0, 5.0, 10.0])]
    stakes, rule = split_stakes(ts, 10000)
    pays = [s * t.odds.value for s, t in zip(stakes, ts)]
    assert "払戻" in rule and max(pays) - min(pays) <= UNIT * 10.0
    no = [Ticket(Bet.of("単勝", i + 1), 0, 0.1, None) for i in range(4)]
    assert split_stakes(no, 1000) == ([300, 300, 200, 200], "均等に配分")  # 端数は前から順に


# ---------------------------------------------------------------- 選択肢

@pytest.fixture
def book16():
    w = wins_of(16)
    return BetBook(make_pred(w, fair_odds(w)))


def test_plan_safe(book16):
    """UT-BT-18 堅実: ◎の複勝 + ◎-○・◎-▲のワイド。4頭以下なら複勝の代わりに単勝。"""
    p = plan_safe(book16, 3000)
    assert [t.bet.key for t in p.tickets] == ["複勝 1", "ワイド 1-2", "ワイド 1-3"]
    small = plan_safe(BetBook(make_pred(wins_of(4))), 3000)
    assert small.tickets[0].bet.key == "単勝 1"


def test_plan_balance_box(book16):
    """UT-BT-19 バランス: 上位5頭の三連複ボックス 10 点。"""
    p = plan_balance(book16, 10000)
    assert sorted(t.bet.horses for t in p.tickets) == sorted(itertools.combinations(range(1, 6), 3))


def test_plan_longshot_formation(book16):
    """UT-BT-20 高配当: 三連単 1着◎○ / 2着◎○▲ / 3着 上位5頭 のフォーメーション 12 点。"""
    p = plan_longshot(book16, 10000)
    assert len(p.tickets) == 12
    assert all(t.bet.horses[0] in (1, 2) and t.bet.horses[1] in (1, 2, 3) for t in p.tickets)


def test_fixed_plan_insufficient_budget(book16):
    """UT-BT-21 予算が点数 × 100 円に足りなければ、買い目を示したうえで予算不足と知らせる。"""
    p = evaluate(plan_balance(book16, 500), book16)
    assert "予算が足りません" in p.note and p.total == 0 and len(p.tickets) == 10


def test_evaluate_disjoint_bets(book16):
    """UT-BT-22 同時に当たらない買い目だけなら、的中率 = 確率の合計、期待払戻 = Σ 金額×オッズ×確率。"""
    p = evaluate(plan_balance(book16, 10000), book16)
    assert p.hit_prob == pytest.approx(sum(t.prob for t in p.tickets))
    assert p.expected_return == pytest.approx(sum(t.stake * t.odds.value * t.prob for t in p.tickets))
    assert p.total == 10000 and p.profit_prob <= p.hit_prob + 1e-12
    assert p.payout_min <= p.payout_max


def test_evaluate_overlapping_bets(book16):
    """UT-BT-23 同時に当たる買い目（複勝とワイド）は重複して数えない。"""
    p = evaluate(plan_safe(book16, 3000), book16)
    assert p.hit_prob == pytest.approx(book16.prob(Bet.of("複勝", 1)))  # ワイドは◎が3着内のときだけ当たる
    assert p.hit_prob < sum(t.prob for t in p.tickets)


def test_evaluate_without_odds():
    """UT-BT-24 オッズがなければ的中率だけ計算し、期待回収率などは None。"""
    book = BetBook(make_pred(wins_of(10)))
    p = evaluate(plan_balance(book, 1000), book)
    assert p.hit_prob > 0 and p.expected_return is None and p.roi is None and p.profit_prob is None


def test_plan_value_requires_odds():
    """UT-BT-25 期待値重視は、オッズがなければ作れないと知らせる。"""
    p = plan_value(BetBook(make_pred(wins_of(10))), 10000)
    assert not p.tickets and "オッズがない" in p.note


def test_plan_value_no_edge_suggests_skip(book16):
    """UT-BT-26 市場がモデルと同じ見立て（妙味なし）なら買い目なし、見送りを勧める。"""
    p = plan_value(book16, 10000)
    assert not p.tickets and "見送り" in p.note


def test_plan_value_picks_underpriced_bets():
    """UT-BT-27 オッズが割安な買い目だけを選び、100円単位・1点は予算の25%以下・合計は予算以内。"""
    w = wins_of(10)
    odds = fair_odds(w)
    odds[1] = round(odds[1] * 2.5, 1)  # 2番人気の単勝だけ大きく割安
    book = BetBook(make_pred(w, odds))
    p = evaluate(plan_value(book, 10000, ValueRule()), book)
    assert p.tickets and all(2 in t.bet.horses for t in p.tickets)  # 割安なのは馬番2が絡む買い目だけ
    assert all(t.ev >= 1.2 and t.prob >= 0.01 for t in p.tickets)
    assert all(t.stake % UNIT == 0 and UNIT <= t.stake <= 2500 for t in p.tickets)
    assert p.total <= 10000 and p.roi > 1


def test_plan_skip():
    """UT-BT-28 見送りは 0 円・的中率 0・期待払戻 0。"""
    p = evaluate(plan_skip(10000), BetBook(make_pred(wins_of(5))))
    assert (p.total, p.hit_prob, p.expected_return, p.roi) == (0, 0.0, 0.0, None)


def test_build_plans(book16):
    """UT-BT-29 5 つの選択肢を決まった順に返す。予算は 100 円単位に切り捨て、100 円未満はエラー。"""
    plans = build_plans(book16, 10050)
    assert [p.key for p in plans] == ["safe", "balance", "longshot", "value", "skip"]
    assert all(p.total <= 10000 for p in plans)
    with pytest.raises(ValueError):
        build_plans(book16, 50)


def test_build_plans_deterministic(book16):
    """UT-BT-30 同じ入力なら選択肢・金額・確率がすべて同じ。"""
    snap = lambda ps: [(p.key, [(t.bet.key, t.stake) for t in p.tickets], p.hit_prob, p.expected_return) for p in ps]  # noqa: E731
    assert snap(build_plans(book16, 8000)) == snap(build_plans(book16, 8000))
    assert not math.isnan(build_plans(book16, 8000)[0].hit_prob)
