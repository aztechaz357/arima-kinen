"""出走表 CSV から予想を出す。

使い方:
  uv run arima-predict data/2026/entries.csv
  uv run arima-predict data/2026/entries.csv --config config/weights.json --detail
"""
from __future__ import annotations

import argparse
import sys

from .model import FACTOR_LABELS, FACTORS, load_config, load_entries, predict

PACE_JA = {"high": "ハイペース", "middle": "ミドルペース", "slow": "スローペース"}
MARKS = ["◎", "○", "▲", "△", "△", "☆"]


def main() -> int:
    ap = argparse.ArgumentParser(description="有馬記念 重み付きスコア予想")
    ap.add_argument("entries", help="出走表 CSV")
    ap.add_argument("--config", default="config/weights.json")
    ap.add_argument("--detail", action="store_true", help="ファクター別の寄与を表示")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    try:
        pred = predict(load_entries(args.entries), cfg)
    except (ValueError, KeyError) as e:
        print(f"入力エラー: {e}", file=sys.stderr)
        return 1

    print(f"展開予想: {PACE_JA[pred.pace]}（先行勢 {pred.n_front} 頭）\n")
    head = f"{'印':<2}{'順':>3} {'馬番':>4}  {'馬名':<14}{'スコア':>7}{'勝率':>8}{'連対率':>8}{'複勝率':>8}"
    has_odds = any(r.horse.odds for r in pred.results)
    if has_odds:
        head += f"{'単勝':>8}{'期待値':>8}"
    print(head)
    for i, r in enumerate(pred.results):
        mark = MARKS[i] if i < len(MARKS) else "  "
        line = (f"{mark:<2}{i + 1:>3} {r.horse.umaban:>4}  {r.horse.name:<14}"
                f"{r.score:>7.2f}{r.win:>8.1%}{r.top2:>8.1%}{r.top3:>8.1%}")
        if has_odds:
            ev = f"{r.ev:>8.2f}" if r.ev is not None else f"{'-':>8}"
            odds = f"{r.horse.odds:>8.1f}" if r.horse.odds else f"{'-':>8}"
            line += odds + ev + ("  ★" if r.ev and r.ev > 1.0 else "")
        print(line)

    if has_odds:
        print("\n期待値 = 勝率 × 単勝オッズ。1.0 を超える馬(★)はモデル上の妙味あり。")

    if args.detail:
        print("\nファクター別寄与（+ は有利、- は不利）")
        print(f"{'馬名':<14}" + "".join(f"{FACTOR_LABELS[k]:>7}" for k in FACTORS))
        for r in pred.results:
            print(f"{r.horse.name:<14}" + "".join(f"{r.contrib[k]:>+8.2f}" for k in FACTORS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
