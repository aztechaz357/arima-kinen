"""買い目の選択肢を HTML（ブラウザで開く 1 ファイル）とターミナル用の文字列にする。"""
from __future__ import annotations

import unicodedata
from html import escape

from .bets import MARKS, BetBook, Plan, Ticket
from .model import Prediction

PACE_JA = {"high": "ハイペース", "middle": "ミドルペース", "slow": "スローペース"}
ODDS_MODE_JA = {
    "table": "オッズ表の実際のオッズ（表にない買い目は単勝オッズから推定）",
    "estimated": "単勝オッズからの推定（JRA の控除率を考慮）",
    "none": "オッズなし（必要オッズのみ表示）",
}


def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def yen(x: float | None) -> str:
    return "—" if x is None else f"{round(x):,}円"


def mark_of(book: BetBook, u: int) -> str:
    i = book.ranking.index(u)
    return MARKS[i] if i < len(MARKS) else ""


def horses_label(book: BetBook, t: Ticket) -> str:
    """HTML 用: 印付きの馬番を太字で、その下に馬名を小さく。"""
    sep = " → " if t.bet.type in ("馬単", "三連単") else " - "
    nums = sep.join(f"{mark_of(book, u)}{u}" for u in t.bet.horses)
    names = " / ".join(book.names[u] for u in t.bet.horses)
    return f'<strong>{escape(nums)}</strong><br><small class="who">{escape(names)}</small>'


def payout_range(p: Plan) -> str:
    if p.payout_min is None:
        return "—"
    if round(p.payout_min) == round(p.payout_max):
        return yen(p.payout_min)
    return f"{yen(p.payout_min)} 〜 {yen(p.payout_max)}"


# ---------------------------------------------------------------- ターミナル

def width(s: str) -> int:
    """ターミナルでの表示幅（全角は 2）。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def ljust(s: str, n: int) -> str:
    return s + " " * max(0, n - width(s))


def rjust(s: str, n: int) -> str:
    return " " * max(0, n - width(s)) + s


def render_text(pred: Prediction, book: BetBook, plans: list[Plan], budget: int) -> str:
    cols = [(12, "l"), (6, "r"), (10, "r"), (8, "r"), (12, "r"), (12, "r")]

    def row(*cells: str) -> str:
        return "".join(ljust(c, w) if a == "l" else rjust(c, w) for c, (w, a) in zip(cells, cols))

    lines = [
        f"予算 {budget:,} 円 / 展開予想: {PACE_JA[pred.pace]} / オッズ: {ODDS_MODE_JA[book.odds_mode]}",
        "",
        row("選択肢", "点数", "購入額", "的中率", "期待回収率", "プラス確率"),
    ]
    for p in plans:
        lines.append(row(p.short, str(p.points), f"{p.total:,}", pct(p.hit_prob),
                         pct(p.roi, 0), pct(p.profit_prob)))
    for p in plans:
        lines += ["", f"■ {p.title}（{p.who}）"]
        if p.note:
            lines.append(f"  {p.note}")
        lines += [f"  ・{h}" for h in p.how_to_buy]
    lines += ["", "期待回収率 100% 超は理論上プラスだが、モデルは未検証・推定オッズは実際と違う。"
              " 買う前に実際のオッズで確かめること。"]
    return "\n".join(lines)


# ---------------------------------------------------------------- HTML

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--text:#1d1d1f;--muted:#6b6b70;--line:#e3e3e0;
--accent:#1f6feb;--good:#1a7f37;--warn:#9a6700;--bad:#cf222e;--bar:#c9d7f2;--chip:#eef1f6}
@media (prefers-color-scheme:dark){:root{--bg:#121214;--card:#1c1c1f;--text:#ececef;--muted:#a0a0a8;
--line:#2e2e33;--accent:#6ea8ff;--good:#4ac26b;--warn:#d4a72c;--bad:#ff6b6b;--bar:#2d4370;--chip:#26262b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.6 system-ui,-apple-system,"Hiragino Sans","Yu Gothic UI","Meiryo",sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:26px;margin:0 0 4px}
h2{font-size:19px;margin:40px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:17px;margin:0}
.sub{color:var(--muted);margin:0}
.meta{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}
.chip{background:var(--chip);border-radius:999px;padding:3px 12px;font-size:13px}
.notice{border-left:4px solid var(--warn);background:var(--card);padding:12px 16px;margin:16px 0;border-radius:6px}
.notice p{margin:4px 0}
.scroll{overflow-x:auto;border-radius:8px}
table{width:100%;border-collapse:collapse;background:var(--card)}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line);vertical-align:middle}
th{font-size:12px;color:var(--muted);font-weight:600;white-space:nowrap}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr:last-child td{border-bottom:none}
.bar{position:relative;min-width:90px}
.bar span{position:absolute;left:0;top:50%;transform:translateY(-50%);height:14px;background:var(--bar);border-radius:3px}
.bar b{position:relative;font-weight:500}
.good{color:var(--good);font-weight:600}.bad{color:var(--bad)}
.tag{font-size:11px;border-radius:4px;padding:1px 6px;margin-left:4px;background:var(--chip);color:var(--muted)}
.cards{display:grid;gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px 20px}
.card .head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.who{color:var(--muted);font-size:13px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:14px 0}
.stat{background:var(--bg);border-radius:8px;padding:8px 12px}
.stat small{display:block;color:var(--muted);font-size:12px}
.stat strong{font-size:18px;font-variant-numeric:tabular-nums}
.how{margin:8px 0 12px;padding-left:20px}
.note{color:var(--warn);font-weight:600}
dl{display:grid;grid-template-columns:max-content 1fr;gap:6px 16px;background:var(--card);padding:16px;border-radius:8px}
dt{font-weight:600}dd{margin:0;color:var(--muted)}
.nowrap{white-space:nowrap}
footer{margin-top:40px;color:var(--muted);font-size:13px}
@media (max-width:640px){.hide-sm{display:none}}
"""


def _bar(x: float, scale: float = 1.0) -> str:
    w = max(0.0, min(100.0, x / scale * 100))
    return f'<div class="bar"><span style="width:{w:.0f}%"></span><b>{pct(x)}</b></div>'


def _roi_cell(roi: float | None) -> str:
    if roi is None:
        return "—"
    cls = "good" if roi > 1 else "bad" if roi < 0.75 else ""
    return f'<span class="{cls}">{pct(roi, 0)}</span>'


def _odds_cell(t: Ticket) -> str:
    if t.odds is None:
        return "—"
    tag = '<span class="tag">推定</span>' if t.odds.source == "推定" else ""
    return f"{t.odds.value:,.1f}{tag}"


def _plan_card(book: BetBook, p: Plan) -> str:
    out = [f'<section class="card" id="{p.key}"><div class="head"><h3>{escape(p.title)}</h3>'
           f'<span class="who">{escape(p.who)}人向け</span></div>',
           f"<p>{escape(p.description)}</p>"]
    if p.note:
        out.append(f'<p class="note">{escape(p.note)}</p>')
    if p.key != "skip" and p.total:
        out.append('<div class="stats">'
                   f'<div class="stat"><small>購入額</small><strong>{p.total:,}円</strong></div>'
                   f'<div class="stat"><small>点数</small><strong>{p.points}点</strong></div>'
                   f'<div class="stat"><small>的中率</small><strong>{pct(p.hit_prob)}</strong></div>'
                   f'<div class="stat"><small>期待回収率</small><strong>{_roi_cell(p.roi)}</strong></div>'
                   f'<div class="stat"><small>プラスになる確率</small><strong>{pct(p.profit_prob)}</strong></div>'
                   f'<div class="stat"><small>当たったときの払戻</small><strong style="font-size:14px">'
                   f'{payout_range(p)}</strong></div></div>')
    out.append('<p><strong>買い方</strong></p><ul class="how">'
               + "".join(f"<li>{escape(h)}</li>" for h in p.how_to_buy) + "</ul>")
    if p.tickets and p.total:
        rows = []
        for t in sorted(p.tickets, key=lambda t: -t.prob):
            ev = t.ev
            ev_html = "—" if ev is None else (f'<span class="good">{ev:.2f}</span>' if ev > 1 else f"{ev:.2f}")
            rows.append(f'<tr><td class="nowrap">{t.bet.type}</td><td>{horses_label(book, t)}</td>'
                        f'<td class="num">{t.stake:,}円</td><td class="num">{pct(t.prob)}</td>'
                        f'<td class="num">{_odds_cell(t)}</td><td class="num hide-sm">{t.break_even:,.1f}</td>'
                        f'<td class="num">{ev_html}</td></tr>')
        out.append('<div class="scroll"><table><thead><tr><th>券種</th><th>買い目</th><th class="num">金額</th>'
                   '<th class="num">的中率</th><th class="num">オッズ</th>'
                   '<th class="num hide-sm">必要オッズ</th><th class="num">期待値</th></tr></thead><tbody>'
                   + "".join(rows) + "</tbody></table></div>")
    out.append("</section>")
    return "".join(out)


def render_html(pred: Prediction, book: BetBook, plans: list[Plan], budget: int, source: str) -> str:
    max_win = max(r.win for r in pred.results)
    comp_rows = "".join(
        f'<tr><td><a href="#{p.key}">{escape(p.short)}</a></td><td class="hide-sm">{escape(p.who)}</td>'
        f'<td class="num">{p.points}</td><td class="num">{p.total:,}円</td><td>{_bar(p.hit_prob)}</td>'
        f'<td class="num">{_roi_cell(p.roi)}</td><td class="num">{pct(p.profit_prob)}</td>'
        f'<td class="num hide-sm">{payout_range(p)}</td></tr>'
        for p in plans)
    pred_rows = "".join(
        f'<tr><td>{MARKS[i] if i < len(MARKS) else ""}</td><td class="num">{r.horse.umaban}</td>'
        f"<td>{escape(r.horse.name)}</td><td>{_bar(r.win, max_win)}</td>"
        f'<td class="num hide-sm">{pct(r.top2)}</td><td class="num">{pct(r.top3)}</td>'
        f'<td class="num">{"—" if not r.horse.odds else f"{r.horse.odds:.1f}"}</td>'
        f'<td class="num">{"—" if r.ev is None else (f"<span class=good>{r.ev:.2f}</span>" if r.ev > 1 else f"{r.ev:.2f}")}</td></tr>'
        for i, r in enumerate(pred.results))
    notices = ["<p><strong>モデルは未検証です。</strong>重みは仮の値で、実データでのバックテストが済むまで確率は目安です。</p>"]
    if book.odds_mode == "estimated":
        notices.append("<p>単勝以外のオッズは <strong>推定</strong> です。実際のオッズとは大きく違うことがあるので、"
                       "買う前に実際のオッズで「必要オッズ」を上回っているか確かめてください。</p>")
    elif book.odds_mode == "none":
        notices.append("<p>オッズがないため期待値は出せません。各買い目の <strong>必要オッズ</strong>"
                       "（これ以上なら期待値がプラス）と実際のオッズを比べてください。</p>")
    notices.append("<p>馬券は損をすることのほうが多い賭けです。予算は失っても困らない額にしてください。</p>")

    return f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>有馬記念 買い目の選択肢</title><style>{CSS}</style></head>
<body><main>
<h1>有馬記念 買い目の選択肢</h1>
<p class="sub">{escape(source)} から作成。どれか 1 つを選ぶ前提で、各選択肢とも予算内で金額を決めています。</p>
<div class="meta"><span class="chip">予算 {budget:,}円</span><span class="chip">{len(pred.results)}頭</span>
<span class="chip">展開予想: {PACE_JA[pred.pace]}</span><span class="chip">オッズ: {escape(ODDS_MODE_JA[book.odds_mode])}</span></div>
<div class="notice">{"".join(notices)}</div>

<h2>選択肢の比較</h2>
<div class="scroll"><table><thead><tr><th>選択肢</th><th class="hide-sm">向いている人</th><th class="num">点数</th><th class="num">購入額</th>
<th>的中率</th><th class="num">期待回収率</th><th class="num">プラスになる確率</th><th class="num hide-sm">当たったときの払戻</th></tr></thead>
<tbody>{comp_rows}</tbody></table></div>

<h2>各選択肢の買い目</h2>
<div class="cards">{"".join(_plan_card(book, p) for p in plans)}</div>

<h2>予想（モデルの確率）</h2>
<div class="scroll"><table><thead><tr><th>印</th><th class="num">馬番</th><th>馬名</th><th>勝率</th><th class="num hide-sm">連対率</th>
<th class="num">複勝率</th><th class="num">単勝オッズ</th><th class="num">期待値</th></tr></thead>
<tbody>{pred_rows}</tbody></table></div>

<h2>用語</h2>
<dl>
<dt>的中率</dt><dd>その選択肢の買い目のどれか 1 つ以上が当たる確率（モデルの確率で、全ての着順を数え上げて計算）。</dd>
<dt>期待回収率</dt><dd>払戻の平均 ÷ 購入額。100% を超えると理論上プラス。オッズが推定なら期待回収率も推定。</dd>
<dt>プラスになる確率</dt><dd>払戻が購入額を上回る確率。的中しても「トリガミ」（払戻 < 購入額）ならプラスに数えない。</dd>
<dt>期待値</dt><dd>買い目ごとの 的中率 × オッズ。1.0 を超える買い目はモデル上の妙味がある。</dd>
<dt>必要オッズ</dt><dd>1 ÷ 的中率。実際のオッズがこれ以上なら期待値が 1.0 を超える。</dd>
<dt>推定オッズ</dt><dd>単勝オッズから市場の見立てを求め、JRA の控除率（単勝・複勝 20%、馬連・ワイド 22.5%、馬単・三連複 25%、三連単 27.5%）を引いて計算した値。</dd>
<dt>払戻がそろうように配分</dt><dd>オッズの低い買い目に多く、高い買い目に少なく賭け、どれが当たっても払戻がほぼ同じになるようにする配分。</dd>
<dt>1/4 ケリー</dt><dd>期待値と的中率から理論上の最適な賭け割合（ケリー基準）を求め、その 1/4 だけ賭ける控えめな方法。</dd>
</dl>
<footer>arima-bets が自動作成。馬券の購入は自分で行ってください。</footer>
</main></body></html>
"""
