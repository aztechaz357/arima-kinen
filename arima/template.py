"""過去データ・出走表の入力枠（CSV）を作る / 入力状況をチェックする。

使い方:
  uv run arima-template 2016-2025              # data/history/arima_2016.csv ... を作る
  uv run arima-template 2026 --entries          # finish 列なしの出走表枠
  uv run arima-check data/history               # 入力状況と不備をチェック

既存のファイルは上書きしない（--force で上書き）。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ENTRY_COLUMNS = [
    "name", "umaban", "age", "carried", "jockey", "ability_index",
    "nakayama_starts", "nakayama_top3", "similar_race_top3", "early_pos",
    "late_rank_avg", "weeks_since_last", "autumn_starts", "jockey_top3_rate",
    "pedigree_score", "qualitative_score", "odds",
]
HISTORY_COLUMNS = ENTRY_COLUMNS + ["finish"]

# 入力がないとモデルの主要部分が働かない列
CORE = ["ability_index", "nakayama_starts", "nakayama_top3", "early_pos",
        "late_rank_avg", "weeks_since_last", "autumn_starts"]

ROWS = 16  # フルゲート。出走頭数が少ない年は余った行を空のままにすれば無視される


def _utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")


def parse_years(spec: str) -> list[int]:
    years: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            years.extend(range(a, b + 1))
        else:
            years.append(int(part))
    return years


def write_template(path: Path, columns: list[str], force: bool) -> bool:
    if path.exists() and not force:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: Excel で開いても文字化けしないように BOM 付きで保存
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for i in range(1, ROWS + 1):
            w.writerow(["", i] + [""] * (len(columns) - 2))
    return True


def template_main() -> int:
    _utf8()
    ap = argparse.ArgumentParser(description="入力枠 CSV を作る")
    ap.add_argument("years", help="年。例: 2016-2025 / 2019,2021 / 2026")
    ap.add_argument("--out", help="出力フォルダ（既定: 過去データは data/history、出走表は data/<年>）")
    ap.add_argument("--entries", action="store_true", help="finish 列なしの出走表枠を作る")
    ap.add_argument("--force", action="store_true", help="既存ファイルを上書きする")
    args = ap.parse_args()

    for y in parse_years(args.years):
        if args.entries:
            path = Path(args.out or f"data/{y}") / "entries.csv"
            cols = ENTRY_COLUMNS
        else:
            path = Path(args.out or "data/history") / f"arima_{y}.csv"
            cols = HISTORY_COLUMNS
        made = write_template(path, cols, args.force)
        print(f"{'作成' if made else 'スキップ（既にある）'}: {path}")
    return 0


# ---------------------------------------------------------------- チェック

def check_file(path: Path) -> tuple[str, list[str]]:
    problems: list[str] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = [r for r in reader if (r.get("name") or "").strip()]

    missing_cols = [c for c in ENTRY_COLUMNS if c not in cols]
    if missing_cols:
        problems.append(f"列が足りない: {', '.join(missing_cols)}")
    if not rows:
        return "未入力", problems

    is_history = "finish" in cols
    umaban = [r.get("umaban", "").strip() for r in rows]
    dup = sorted({u for u in umaban if umaban.count(u) > 1})
    if dup:
        problems.append(f"馬番が重複: {', '.join(dup)}")

    def num(r: dict, c: str) -> float | None:
        v = (r.get(c) or "").strip()
        if v in ("", "-"):
            return None
        try:
            return float(v)
        except ValueError:
            problems.append(f"{r['name']}: {c} が数値でない ({v})")
            return None

    for r in rows:
        ep = num(r, "early_pos")
        if ep is not None and not 0 <= ep <= 1:
            problems.append(f"{r['name']}: early_pos は 0〜1 ({ep})")
        jr = num(r, "jockey_top3_rate")
        if jr is not None and not 0 <= jr <= 1:
            problems.append(f"{r['name']}: jockey_top3_rate は 0〜1 ({jr})")
        ns, nt = num(r, "nakayama_starts"), num(r, "nakayama_top3")
        if ns is not None and nt is not None and nt > ns:
            problems.append(f"{r['name']}: nakayama_top3 が nakayama_starts より多い")
        for c in ENTRY_COLUMNS[2:]:
            if c not in ("jockey", "early_pos", "jockey_top3_rate", "nakayama_starts", "nakayama_top3"):
                num(r, c)

    if is_history:
        fins = [num(r, "finish") for r in rows]
        given = [int(x) for x in fins if x is not None]
        if not given:
            problems.append("finish（着順）が未入力。バックテストでは読み飛ばされる")
        else:
            dup_f = sorted({x for x in given if given.count(x) > 1 and x > 3})
            if dup_f:
                problems.append(f"着順が重複: {', '.join(map(str, dup_f))}（同着なら問題なし）")
            if len(given) < len(rows):
                problems.append(f"着順が空欄の馬が {len(rows) - len(given)} 頭（中止・除外なら 99 を入れる）")
            for k in (1, 2, 3):
                if given.count(k) != 1:
                    problems.append(f"{k}着の馬が {given.count(k)} 頭（1頭であるべき。同着なら要確認）")

    filled = sum(1 for r in rows for c in CORE if (r.get(c) or "").strip())
    pct = filled / (len(rows) * len(CORE))
    status = f"{len(rows)}頭 / 主要列の入力率 {pct:.0%}"
    return status, problems


def check_main() -> int:
    _utf8()
    ap = argparse.ArgumentParser(description="入力 CSV の入力状況と不備をチェック")
    ap.add_argument("paths", nargs="+", help="CSV ファイルまたはフォルダ")
    args = ap.parse_args()

    files: list[Path] = []
    for p in map(Path, args.paths):
        files.extend(sorted(p.glob("*.csv")) if p.is_dir() else [p])
    if not files:
        print("CSV が見つかりません", file=sys.stderr)
        return 1

    n_bad = 0
    for path in files:
        status, problems = check_file(path)
        print(f"{'NG' if problems else 'OK'}  {path}  {status}")
        for msg in problems:
            print(f"      - {msg}")
        n_bad += bool(problems)
    print(f"\n{len(files)} ファイル中 {n_bad} ファイルに要確認あり")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(template_main())
