"""予想結果から「何を・どれだけ・どう買うか」の選択肢を作る。

流れ:
  1. モデルの勝率から、1〜3着の全ての並びの確率を Harville 公式で計算する
  2. そこから各券種・各買い目の的中確率を出す
  3. オッズを決める: オッズ表（実際のオッズ）> 単勝オッズ > 単勝オッズからの推定（控除率を考慮）
  4. 性格の違う買い方（選択肢）を作り、予算を 100 円単位で配分する
  5. 選択肢ごとに、的中率・期待回収率・プラスになる確率・払戻の幅を厳密に計算する

決定論的（乱数なし）。馬券の購入は行わない。
"""
from __future__ import annotations

import csv
import itertools
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .model import Prediction

UNIT = 100  # 馬券の最低単位（円）

BET_TYPES = ["単勝", "複勝", "馬連", "ワイド", "馬単", "三連複", "三連単"]
SIZE = {"単勝": 1, "複勝": 1, "馬連": 2, "ワイド": 2, "馬単": 2, "三連複": 3, "三連単": 3}
ORDERED = {"馬単", "三連単"}  # 着順どおりに当てる券種
# JRA の控除率（売上のうち払い戻しに回らない割合）
TAKEOUT = {"単勝": 0.20, "複勝": 0.20, "馬連": 0.225, "ワイド": 0.225,
           "馬単": 0.25, "三連複": 0.25, "三連単": 0.275}


# ---------------------------------------------------------------- 買い目

@dataclass(frozen=True)
class Bet:
    type: str
    horses: tuple[int, ...]  # 馬番。順序のない券種は昇順に並べる

    @staticmethod
    def of(bet_type: str, *horses: int) -> "Bet":
        if bet_type not in BET_TYPES:
            raise ValueError(f"券種が不正: {bet_type}")
        if len(horses) != SIZE[bet_type] or len(set(horses)) != len(horses):
            raise ValueError(f"{bet_type} の馬番は異なる {SIZE[bet_type]} 頭: {horses}")
        hs = tuple(horses) if bet_type in ORDERED else tuple(sorted(horses))
        return Bet(bet_type, hs)

    @property
    def combo(self) -> str:
        sep = "→" if self.type in ORDERED else "-"
        return sep.join(str(h) for h in self.horses)

    @property
    def key(self) -> str:
        return f"{self.type} {self.combo}"


def place_slots(n: int) -> int:
    """複勝が何着まで当たりか（JRA: 8頭以上は3着まで、5〜7頭は2着まで、4頭以下は発売なし）。"""
    return 3 if n >= 8 else 2 if n >= 5 else 0


def hits(bet: Bet, order: tuple[int, int, int], n: int) -> bool:
    """1〜3着の馬番 order のとき、bet が当たりか。"""
    a, b, c = order
    h = bet.horses
    t = bet.type
    if t == "単勝":
        return h[0] == a
    if t == "複勝":
        return h[0] in order[:place_slots(n)]
    if t == "馬連":
        return set(h) == {a, b}
    if t == "ワイド":
        return set(h) <= {a, b, c}
    if t == "馬単":
        return h == (a, b)
    if t == "三連複":
        return set(h) == {a, b, c}
    if t == "三連単":
        return h == (a, b, c)
    raise ValueError(t)


# ---------------------------------------------------------------- 確率

def order_probs(umaban: list[int], win: list[float]) -> dict[tuple[int, int, int], float]:
    """1〜3着の全ての並びの確率（Harville 公式）。合計は 1。"""
    floored = [max(p, 1e-9) for p in win]
    total = sum(floored)
    w = [p / total for p in floored]
    out: dict[tuple[int, int, int], float] = {}
    for i, j, k in itertools.permutations(range(len(w)), 3):
        out[(umaban[i], umaban[j], umaban[k])] = (
            w[i] * w[j] / (1 - w[i]) * w[k] / (1 - w[i] - w[j]))
    return out


def bet_tables(orders: dict[tuple[int, int, int], float], n: int) -> dict[str, dict[tuple, float]]:
    """券種ごとに、買い目 → 的中確率 の表を作る（並びの確率を足し上げる）。"""
    t: dict[str, defaultdict] = {k: defaultdict(float) for k in BET_TYPES}
    slots = place_slots(n)
    for (a, b, c), p in orders.items():
        t["単勝"][(a,)] += p
        for x in (a, b, c)[:slots]:
            t["複勝"][(x,)] += p
        t["馬単"][(a, b)] += p
        t["馬連"][tuple(sorted((a, b)))] += p
        for pair in itertools.combinations(sorted((a, b, c)), 2):
            t["ワイド"][pair] += p
        t["三連複"][tuple(sorted((a, b, c)))] += p
        t["三連単"][(a, b, c)] += p
    return {k: dict(v) for k, v in t.items()}


# ---------------------------------------------------------------- オッズ

@dataclass(frozen=True)
class Odds:
    value: float
    source: str  # "実際" / "推定"


def load_odds_table(path: str | Path) -> dict[str, float]:
    """オッズ表 CSV（列: type,combo,odds）を読む。combo は 3-7 / 3→7 / 3>7 などの区切りでよい。"""
    table: dict[str, float] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            t = (row.get("type") or "").strip()
            if not t:
                continue
            nums = [int(x) for x in re.findall(r"\d+", row.get("combo") or "")]
            try:
                bet = Bet.of(t, *nums)
                odds = float(row["odds"])
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f"{path} {i}行目: {e}") from None
            if odds < 1.0:
                raise ValueError(f"{path} {i}行目: オッズは 1.0 以上 ({odds})")
            table[bet.key] = odds
    return table


def estimate_odds(market_prob: float, bet_type: str) -> float:
    """市場の確率と控除率からオッズを推定する（0.1 未満切り捨て、最低 1.0 = 元返し）。"""
    raw = (1 - TAKEOUT[bet_type]) / max(market_prob, 1e-12)
    return max(1.0, math.floor(raw * 10 + 1e-9) / 10)


# ---------------------------------------------------------------- 買い目の集合

@dataclass
class Ticket:
    bet: Bet
    stake: int
    prob: float
    odds: Odds | None

    @property
    def ev(self) -> float | None:
        """期待値（1 円あたりの平均払戻）。1.0 を超えると理論上プラス。"""
        return self.prob * self.odds.value if self.odds else None

    @property
    def break_even(self) -> float:
        """必要オッズ: これ以上のオッズなら期待値が 1.0 を超える。"""
        return 1.0 / self.prob if self.prob > 0 else math.inf


@dataclass
class Plan:
    key: str
    short: str          # 比較表用の短い名前
    title: str
    who: str            # どんな人向けか
    description: str
    how_to_buy: list[str]
    tickets: list[Ticket] = field(default_factory=list)
    note: str = ""      # 買い目なし・予算不足などの説明
    # 以下は evaluate() で計算する
    total: int = 0
    hit_prob: float = 0.0
    expected_return: float | None = None
    profit_prob: float | None = None
    payout_min: float | None = None
    payout_max: float | None = None

    @property
    def points(self) -> int:
        return len(self.tickets)

    @property
    def roi(self) -> float | None:
        """期待回収率（払戻の期待値 ÷ 購入額）。"""
        if self.expected_return is None or self.total == 0:
            return None
        return self.expected_return / self.total


class BetBook:
    """1 レース分の、全ての買い目の的中確率とオッズ。"""

    def __init__(self, pred: Prediction, odds_table: dict[str, float] | None = None):
        horses = [r.horse for r in pred.results]
        self.n = len(horses)
        if self.n < 3:
            raise ValueError("買い目を作るには 3 頭以上必要です")
        self.ranking = [h.umaban for h in horses]  # スコア順
        self.names = {h.umaban: h.name for h in horses}
        self.orders = order_probs(self.ranking, [r.win for r in pred.results])
        self.model = bet_tables(self.orders, self.n)
        self.win_odds = {h.umaban: h.odds for h in horses if h.odds}
        self.odds_table = odds_table or {}
        if len(self.win_odds) == self.n:
            implied = [1.0 / self.win_odds[u] for u in self.ranking]
            s = sum(implied)
            self.market = bet_tables(order_probs(self.ranking, [x / s for x in implied]), self.n)
        else:
            self.market = None

    @property
    def odds_mode(self) -> str:
        if self.odds_table:
            return "table"
        if self.market:
            return "estimated"
        return "none"

    def prob(self, bet: Bet) -> float:
        return self.model[bet.type].get(bet.horses, 0.0)

    def odds(self, bet: Bet) -> Odds | None:
        if bet.key in self.odds_table:
            return Odds(self.odds_table[bet.key], "実際")
        if bet.type == "単勝" and bet.horses[0] in self.win_odds:
            return Odds(self.win_odds[bet.horses[0]], "実際")
        if self.market is not None:
            mp = self.market[bet.type].get(bet.horses, 0.0)
            return Odds(estimate_odds(mp, bet.type), "推定")
        return None

    def ticket(self, bet: Bet, stake: int = 0) -> Ticket:
        return Ticket(bet, stake, self.prob(bet), self.odds(bet))

    def available(self, bet_type: str) -> bool:
        return not (bet_type == "複勝" and place_slots(self.n) == 0)


# ---------------------------------------------------------------- 予算の配分

def allocate(weights: list[float], budget: int, unit: int = UNIT) -> list[int] | None:
    """予算を重みに比例して unit 円単位で配分する（各 unit 円以上）。足りなければ None。"""
    k = len(weights)
    units = budget // unit
    if k == 0 or units < k:
        return None
    total_w = sum(weights)
    extra = units - k  # 1 単位ずつ配った残り
    raw = [extra * w / total_w for w in weights]
    base = [math.floor(x) for x in raw]
    left = extra - sum(base)
    order = sorted(range(k), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:left]:
        base[i] += 1
    return [(1 + b) * unit for b in base]


def split_stakes(tickets: list[Ticket], budget: int) -> tuple[list[int] | None, str]:
    """オッズが全てあれば「どれが当たっても払戻がほぼ同じ」になるよう配分、なければ均等。"""
    if tickets and all(t.odds for t in tickets):
        return allocate([1.0 / t.odds.value for t in tickets], budget), "払戻がそろうように配分"
    return allocate([1.0] * len(tickets), budget), "均等に配分"


# ---------------------------------------------------------------- 選択肢

MARKS = ["◎", "○", "▲", "△", "△", "☆"]


def _mark(book: BetBook, u: int) -> str:
    i = book.ranking.index(u)
    return MARKS[i] if i < len(MARKS) else ""


def _fixed_plan(book: BetBook, budget: int, key: str, short: str, title: str, who: str,
                description: str, bets: list[Bet], how: list[str]) -> Plan:
    plan = Plan(key, short, title, who, description, how)
    tickets = [book.ticket(b) for b in bets]
    stakes, rule = split_stakes(tickets, budget)
    if stakes is None:
        plan.note = f"予算が足りません（{len(tickets)} 点 × {UNIT} 円 = {len(tickets) * UNIT:,} 円以上が必要）"
        plan.tickets = tickets
        return plan
    for t, s in zip(tickets, stakes):
        t.stake = s
    plan.tickets = tickets
    plan.how_to_buy = how + [f"金額は{rule}（合計 {sum(stakes):,} 円）"]
    return plan


def plan_safe(book: BetBook, budget: int) -> Plan:
    r = book.ranking
    bets: list[Bet] = []
    how: list[str] = []
    if book.available("複勝"):
        bets.append(Bet.of("複勝", r[0]))
        how.append(f"複勝 {r[0]}（◎）")
    else:
        bets.append(Bet.of("単勝", r[0]))
        how.append(f"単勝 {r[0]}（◎）※複勝の発売がない頭数")
    bets += [Bet.of("ワイド", r[0], r[1]), Bet.of("ワイド", r[0], r[2])]
    how.append(f"ワイド {r[0]}-{r[1]}、{r[0]}-{r[2]}（◎-○、◎-▲）")
    return _fixed_plan(book, budget, "safe", "堅実", "堅実（的中重視）", "当たる回数を重視したい",
                       "本命が 3 着以内に来れば当たりやすい買い方。払戻は小さめ。", bets, how)


def plan_balance(book: BetBook, budget: int) -> Plan:
    top = book.ranking[:5]
    bets = [Bet.of("三連複", *c) for c in itertools.combinations(top, 3)]
    marks = "".join(_mark(book, u) for u in top)
    how = [f"三連複 ボックス {'・'.join(map(str, top))}（{marks}）{len(bets)} 点"]
    return _fixed_plan(book, budget, "balance", "バランス", "バランス（三連複ボックス）", "当たりやすさと配当の両方がほしい",
                       "上位 5 頭のうち 3 頭が 1〜3 着を占めれば当たり（順番は問わない）。", bets, how)


def plan_longshot(book: BetBook, budget: int) -> Plan:
    r = book.ranking
    first, second, third = r[:2], r[:3], r[:5]
    bets = [Bet.of("三連単", a, b, c)
            for a in first for b in second for c in third if len({a, b, c}) == 3]
    how = [f"三連単 フォーメーション 1着 {'・'.join(map(str, first))} / "
           f"2着 {'・'.join(map(str, second))} / 3着 {'・'.join(map(str, third))}（{len(bets)} 点）"]
    return _fixed_plan(book, budget, "longshot", "高配当", "高配当狙い（三連単）", "当たりは少なくても大きく勝ちたい",
                       "着順まで当てる買い方。当たれば配当は大きいが、的中率は低い。", bets, how)


@dataclass(frozen=True)
class ValueRule:
    min_ev: float = 1.2        # 期待値がこれ以上の買い目だけ
    min_prob: float = 0.01     # 的中確率がこれ以上の買い目だけ（極端な穴を除く）
    kelly_fraction: float = 0.25
    max_share: float = 0.25    # 1 点に予算の何割まで
    max_tickets: int = 8
    top_n: int = 6             # 2頭・3頭の券種は上位何頭から組み合わせるか


def value_candidates(book: BetBook, top_n: int) -> list[Bet]:
    r = book.ranking
    top = r[:top_n]
    out = [Bet.of("単勝", u) for u in r]
    if book.available("複勝"):
        out += [Bet.of("複勝", u) for u in r]
    for a, b in itertools.combinations(top, 2):
        out += [Bet.of("馬連", a, b), Bet.of("ワイド", a, b), Bet.of("馬単", a, b), Bet.of("馬単", b, a)]
    out += [Bet.of("三連複", *c) for c in itertools.combinations(top, 3)]
    out += [Bet.of("三連単", *p) for p in itertools.permutations(top[:5], 3)]
    return out


def plan_value(book: BetBook, budget: int, rule: ValueRule = ValueRule()) -> Plan:
    plan = Plan("value", "期待値", "期待値重視（オッズとのズレを狙う）", "長い目で回収率を上げたい",
                "モデルの的中確率 × オッズ が高い買い目だけを、ケリー基準の 1/4 で買う。", [])
    if book.odds_mode == "none":
        plan.note = "オッズがないため作れません（単勝オッズかオッズ表を入れてください）"
        return plan
    cands = []
    for bet in value_candidates(book, rule.top_n):
        t = book.ticket(bet)
        if t.odds is None or t.odds.value <= 1.0 or t.prob < rule.min_prob or t.ev < rule.min_ev:
            continue
        kelly = (t.prob * t.odds.value - 1) / (t.odds.value - 1)
        cands.append((kelly, t))
    cands.sort(key=lambda x: (-x[0], x[1].bet.key))
    chosen = []
    for kelly, t in cands[:rule.max_tickets]:
        stake = min(kelly * rule.kelly_fraction, rule.max_share) * budget
        stake = int(stake // UNIT) * UNIT
        if stake >= UNIT:
            t.stake = stake
            chosen.append(t)
    total = sum(t.stake for t in chosen)
    if total > budget:  # 予算を超えたら比率を保って縮める
        for t in chosen:
            t.stake = max(UNIT, int(t.stake * budget / total // UNIT) * UNIT)
        while sum(t.stake for t in chosen) > budget:
            chosen.pop()
    if not chosen:
        plan.note = f"期待値 {rule.min_ev} 以上の買い目がありません。見送りも立派な選択肢です。"
        return plan
    plan.tickets = chosen
    src = "推定オッズ" if any(t.odds.source == "推定" for t in chosen) else "実際のオッズ"
    plan.how_to_buy = [f"{t.bet.key} を {t.stake:,} 円" for t in chosen] + [
        f"{src}で期待値 {rule.min_ev} 以上・的中確率 {rule.min_prob:.0%} 以上の買い目から、"
        f"1/4 ケリーで金額を決めた（合計 {sum(t.stake for t in chosen):,} 円。予算の残りは買わない）"]
    return plan


def plan_skip(budget: int) -> Plan:
    return Plan("skip", "見送り", "見送り", "モデルに自信が持てない・妙味がない",
                "買わない。予算はそのまま残る。モデルが未検証のうちは有力な選択肢。",
                ["何も買わない"], note="")


# ---------------------------------------------------------------- 評価

def evaluate(plan: Plan, book: BetBook) -> Plan:
    """選択肢の的中率・期待回収率・プラスになる確率・払戻の幅を、全ての着順を数え上げて計算する。"""
    active = [t for t in plan.tickets if t.stake > 0]
    plan.total = sum(t.stake for t in active)
    if not active:
        plan.hit_prob = 0.0
        plan.expected_return = 0.0 if plan.key == "skip" else None
        return plan
    have_odds = all(t.odds for t in active)
    hit = 0.0
    exp = 0.0
    profit = 0.0
    payouts: list[float] = []
    for order, p in book.orders.items():
        won = [t for t in active if hits(t.bet, order, book.n)]
        if not won:
            continue
        hit += p
        if have_odds:
            pay = sum(t.stake * t.odds.value for t in won)
            exp += p * pay
            payouts.append(pay)
            if pay > plan.total:
                profit += p
    plan.hit_prob = hit
    if have_odds:
        plan.expected_return = exp
        plan.profit_prob = profit
        plan.payout_min = min(payouts) if payouts else 0.0
        plan.payout_max = max(payouts) if payouts else 0.0
    return plan


def build_plans(book: BetBook, budget: int, rule: ValueRule = ValueRule()) -> list[Plan]:
    if budget < UNIT:
        raise ValueError(f"予算は {UNIT} 円以上にしてください")
    budget = budget // UNIT * UNIT
    plans = [plan_safe(book, budget), plan_balance(book, budget),
             plan_longshot(book, budget), plan_value(book, budget, rule), plan_skip(budget)]
    return [evaluate(p, book) for p in plans]
