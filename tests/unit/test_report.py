"""arima/report.py の単体テスト（テスト設計書 UT-R-xx）。"""
from __future__ import annotations

import pytest

from arima.bets import BetBook, build_plans
from arima.model import Prediction, Result, harville_place_probs, softmax
from arima.report import ljust, pct, render_html, render_text, rjust, width, yen
from tests.conftest import make_horse


def make_book(odds: bool = True, name: str | None = None):
    w = softmax([-0.3 * i for i in range(8)], 1.0)
    top2, top3 = harville_place_probs(w)
    results = [Result(make_horse(i + 1, name=(name if i == 0 and name else f"馬{i + 1}"),
                                 odds=(round(0.8 / w[i], 1) if odds else None)), -i, {}, w[i], top2[i], top3[i])
               for i in range(8)]
    pred = Prediction("slow", 1, results)
    book = BetBook(pred)
    return pred, book, build_plans(book, 10000)


@pytest.mark.parametrize("s, w", [("abc", 3), ("堅実", 4), ("三連複 1-2", 10), ("", 0), ("◎", 1)])
def test_width(s, w):
    """UT-R-01 ターミナル表示幅は全角 2・半角 1（◎ などあいまいな幅の記号は 1）。"""
    assert width(s) == w


def test_justify():
    """UT-R-02 全角を含んでも表示幅でそろえる。"""
    assert ljust("堅実", 6) == "堅実  " and rjust("12", 5) == "   12"
    assert width(ljust("バランス", 12)) == 12


def test_formatters():
    """UT-R-03 パーセントと円の表記。値がなければ —。"""
    assert (pct(0.1234), pct(1.06, 0), pct(None)) == ("12.3%", "106%", "—")
    assert (yen(12345.6), yen(None)) == ("12,346円", "—")


def test_render_text_lists_all_plans():
    """UT-R-04 ターミナル出力に、予算・展開・全選択肢・買い方が出る。"""
    pred, book, plans = make_book()
    text = render_text(pred, book, plans, 10000)
    assert "予算 10,000 円" in text and "スローペース" in text
    for p in plans:
        assert p.short in text and f"■ {p.title}" in text


def test_render_html_structure():
    """UT-R-05 HTML に比較表・各選択肢のカード（リンク先）・予想表・用語集がある。"""
    pred, book, plans = make_book()
    html = render_html(pred, book, plans, 10000, "data/x.csv")
    assert html.startswith("<!doctype html>") and html.rstrip().endswith("</html>")
    for p in plans:
        assert f'href="#{p.key}"' in html and f'id="{p.key}"' in html
    for heading in ("選択肢の比較", "各選択肢の買い目", "予想（モデルの確率）", "用語"):
        assert heading in html
    assert "推定" in html  # 単勝以外は推定オッズ


def test_render_html_escapes_names():
    """UT-R-06 馬名などの文字列は HTML エスケープされる（CSV に < > & があっても壊れない）。"""
    pred, book, plans = make_book(name="<b>A&B</b>")
    html = render_html(pred, book, plans, 10000, "<x>.csv")
    assert "<b>A&B</b>" not in html and "&lt;b&gt;A&amp;B&lt;/b&gt;" in html
    assert "&lt;x&gt;.csv" in html


def test_render_html_without_odds_explains_break_even():
    """UT-R-07 オッズがなければ、必要オッズで判断するよう案内し、期待値重視は作れないと表示する。"""
    pred, book, plans = make_book(odds=False)
    html = render_html(pred, book, plans, 10000, "x.csv")
    assert "オッズがないため期待値は出せません" in html
    assert "オッズがないため作れません" in html
