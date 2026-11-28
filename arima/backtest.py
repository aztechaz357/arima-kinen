"""過去の有馬記念でモデルを検証し、必要なら重みを調整する。

使い方:
  uv run arima-backtest data/history
  uv run arima-backtest data/history --tune --out config/weights.tuned.json

history フォルダには 1 年 1 ファイルで、出走表と同じ列 + finish（確定着順）列を入れる。

--tune では「年を 1 つ抜いて残りで調整 → 抜いた年で評価」を全年で繰り返す
（leave-one-year-out）ので、表示される成績は調整に使っていない年での成績になる。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from .model import FACTORS, factor_zscores, harville_place_probs, load_config, load_entries, softmax


@dataclass
class Race:
    name: str
    z: dict[str, list[float]]
    finish: list[int]  # 出走順に並んだ確定着順（競走中止などは 99）


def load_races(folder: str | Path, params: dict) -> list[Race]:
    races = []
    skipped = []
    for path in sorted(Path(folder).glob("*.csv")):
        try:
            horses = load_entries(path)
        except ValueError:
            horses = []  # 未入力の枠
        if not any(h.finish for h in horses):
            skipped.append(path.name)
            continue
        if not any(h.finish == 1 for h in horses):
            skipped.append(f"{path.name}（1着の馬がいない）")
            continue
        _, _, z = factor_zscores(horses, params)
        races.append(Race(path.stem, z, [h.finish or 99 for h in horses]))
    if skipped:
        print(f"（着順未入力のため除外: {', '.join(skipped)}）\n")
    if not races:
        raise SystemExit(f"{folder}: 着順(finish)まで入力済みの CSV がまだありません")
    return races


def win_probs(race: Race, weights: dict, temperature: float) -> list[float]:
    n = len(race.finish)
    scores = [sum(weights[k] * race.z[k][i] for k in FACTORS) for i in range(n)]
    return softmax(scores, temperature)


def top3_loglik(race: Race, weights: dict, temperature: float) -> float:
    """実際の 1→2→3 着の順番が出る対数尤度（Plackett-Luce）。大きいほど良い。"""
    p = win_probs(race, weights, temperature)
    order = sorted(range(len(p)), key=lambda i: race.finish[i])[:3]
    ll, used = 0.0, 0.0
    for i in order:
        ll += math.log(max(p[i], 1e-12) / max(1.0 - used, 1e-12))
        used += p[i]
    return ll


def objective(races: list[Race], weights: dict, temperature: float,
              base: dict, l2: float) -> float:
    ll = sum(top3_loglik(r, weights, temperature) for r in races) / len(races)
    reg = l2 * sum((weights[k] - base[k]) ** 2 for k in FACTORS)
    return ll - reg


def tune(races: list[Race], cfg: dict, l2: float, rounds: int = 6) -> dict:
    """座標探索で重みと温度を調整する（乱数なし＝毎回同じ結果）。"""
    base = dict(cfg["weights"])
    w = dict(base)
    t = cfg["params"]["temperature"]
    best = objective(races, w, t, base, l2)
    step = 0.4
    for _ in range(rounds):
        improved = True
        while improved:
            improved = False
            for k in FACTORS:
                for d in (step, -step):
                    cand = dict(w)
                    cand[k] = max(0.0, w[k] + d)
                    v = objective(races, cand, t, base, l2)
                    if v > best + 1e-9:
                        w, best, improved = cand, v, True
            for tt in (t * (1 + step / 2), t / (1 + step / 2)):
                v = objective(races, w, tt, base, l2)
                if v > best + 1e-9:
                    t, best, improved = tt, v, True
        step /= 2
    out = copy.deepcopy(cfg)
    out["weights"] = {k: round(v, 3) for k, v in w.items()}
    out["params"]["temperature"] = round(t, 3)
    return out


def evaluate(race: Race, weights: dict, temperature: float) -> dict:
    p = win_probs(race, weights, temperature)
    rank = sorted(range(len(p)), key=lambda i: -p[i])
    actual_top3 = {i for i, f in enumerate(race.finish) if f <= 3}
    _, top3 = harville_place_probs(p)
    honmei = rank[0]
    return {
        "honmei_finish": race.finish[honmei],
        "box5_hit": actual_top3 <= set(rank[:5]),
        "winner_rank": rank.index(next(i for i, f in enumerate(race.finish) if f == 1)) + 1,
        "loglik": top3_loglik(race, weights, temperature),
        "honmei_top3_prob": top3[honmei],
    }


def report(rows: list[tuple[str, dict]]) -> None:
    print(f"{'レース':<16}{'◎着順':>6}{'勝ち馬の予想順位':>12}{'5頭BOX三連複':>12}")
    for name, e in rows:
        print(f"{name:<16}{e['honmei_finish']:>6}{e['winner_rank']:>12}{'的中' if e['box5_hit'] else '-':>12}")
    n = len(rows)
    win = sum(e["honmei_finish"] == 1 for _, e in rows)
    plc = sum(e["honmei_finish"] <= 3 for _, e in rows)
    box = sum(e["box5_hit"] for _, e in rows)
    ll = sum(e["loglik"] for _, e in rows) / n
    print(f"\n◎勝率 {win}/{n}   ◎複勝率 {plc}/{n}   5頭BOX三連複 {box}/{n}"
          f"   平均対数尤度 {ll:.3f}（ランダム予想 {math.log(1/16) + math.log(1/15) + math.log(1/14):.3f}）")


def main() -> int:
    ap = argparse.ArgumentParser(description="有馬記念モデルのバックテスト")
    ap.add_argument("history", help="過去レース CSV のフォルダ")
    ap.add_argument("--config", default="config/weights.json")
    ap.add_argument("--tune", action="store_true", help="重みを調整する（leave-one-year-out で評価）")
    ap.add_argument("--l2", type=float, default=0.3, help="初期重みから離れすぎないための正則化の強さ")
    ap.add_argument("--out", help="調整後の重みの保存先（全年で調整したもの）")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    races = load_races(args.history, cfg["params"])
    t0 = cfg["params"]["temperature"]

    print(f"== 現在の重み（{args.config}）での成績 ==")
    report([(r.name, evaluate(r, cfg["weights"], t0)) for r in races])

    if not args.tune:
        return 0

    if len(races) < 3:
        raise SystemExit("調整には 3 レース以上必要です")
    print("\n== leave-one-year-out（調整に使っていない年での成績）==")
    rows = []
    for i, held in enumerate(races):
        tuned = tune(races[:i] + races[i + 1:], cfg, args.l2)
        rows.append((held.name, evaluate(held, tuned["weights"], tuned["params"]["temperature"])))
    report(rows)

    final = tune(races, cfg, args.l2)
    print("\n== 全年で調整した重み ==")
    for k in FACTORS:
        print(f"  {k:<12}{cfg['weights'][k]:>6.2f} -> {final['weights'][k]:>6.2f}")
    print(f"  {'temperature':<12}{t0:>6.2f} -> {final['params']['temperature']:>6.2f}")
    if args.out:
        Path(args.out).write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n保存しました: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
