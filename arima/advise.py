"""予想から買い目の選択肢を作り、ターミナルと HTML に出す。

使い方:
  uv run arima-bets data/2026/entries.csv --budget 10000 --html reports/bets.html
  uv run arima-bets data/2026/entries.csv --budget 5000 --odds data/2026/odds.csv --html reports/bets.html
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .bets import BetBook, build_plans, load_odds_table
from .model import load_config, load_entries, predict
from .report import render_html, render_text


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="予想から買い目の選択肢を作る")
    ap.add_argument("entries", help="出走表 CSV")
    ap.add_argument("--budget", type=int, default=10000, help="予算（円。100 円単位に切り捨て）")
    ap.add_argument("--odds", help="オッズ表 CSV（列: type,combo,odds）")
    ap.add_argument("--html", help="HTML の保存先")
    ap.add_argument("--config", default="config/weights.json")
    args = ap.parse_args()

    try:
        pred = predict(load_entries(args.entries), load_config(args.config))
        table = load_odds_table(args.odds) if args.odds else None
        book = BetBook(pred, table)
        plans = build_plans(book, args.budget)
    except (ValueError, KeyError) as e:
        print(f"入力エラー: {e}", file=sys.stderr)
        return 1

    budget = args.budget // 100 * 100
    print(render_text(pred, book, plans, budget))
    if args.html:
        out = Path(args.html)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_html(pred, book, plans, budget, Path(args.entries).as_posix()), encoding="utf-8")
        print(f"\nHTML を保存しました: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
