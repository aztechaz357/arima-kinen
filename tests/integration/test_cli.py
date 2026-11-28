"""コマンドを別プロセスで動かす統合テスト（テスト設計書 IT-xx）。

ファイル入出力・引数解析・終了コード・表示までを通しで確認する。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from arima.model import FACTORS, load_config
from arima.template import ENTRY_COLUMNS
from tests.conftest import CONFIG_PATH, ROOT, SAMPLE_DIR, valid_rows, write_csv

pytestmark = pytest.mark.integration


COMMANDS = {
    # コマンド名 → 実行する関数（pyproject.toml の [project.scripts] と同じ）
    "predict": "arima.predict:main",
    "backtest": "arima.backtest:main",
    "template": "arima.template:template_main",
    "check": "arima.template:check_main",
    "bets": "arima.advise:main",
}


def run(command: str, *args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    """コマンドを別プロセスで実行する（uv run arima-<command> と同じ関数を呼ぶ）。"""
    module, func = COMMANDS[command].split(":")
    code = f"import sys; from {module} import {func}; sys.exit({func}())"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    return subprocess.run(
        [sys.executable, "-c", code, *map(str, args)],
        cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )


SAMPLE_ENTRIES = SAMPLE_DIR / "entries.csv"
SAMPLE_HISTORY = SAMPLE_DIR / "history"


# ---------------------------------------------------------------- arima-predict

def test_predict_sample():
    """IT-01 架空サンプルで予想が出る（16頭・印・展開・期待値）。"""
    p = run("predict", SAMPLE_ENTRIES)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    assert lines[0].startswith("展開予想: ")
    horse_lines = [ln for ln in lines if "架空2026-" in ln]
    assert len(horse_lines) == 16
    assert horse_lines[0].startswith("◎") and horse_lines[1].startswith("○")
    assert "期待値" in p.stdout


def test_predict_detail():
    """IT-02 --detail でファクター別寄与の表が出る。"""
    p = run("predict", SAMPLE_ENTRIES, "--detail")
    assert p.returncode == 0, p.stderr
    assert "ファクター別寄与" in p.stdout
    assert all(label in p.stdout for label in ("能力", "中山適性", "枠順", "位置取り", "定性"))
    assert p.stdout.count("架空2026-") == 32


def test_predict_without_odds(tmp_path):
    """IT-03 オッズがなければ期待値の列を出さない。"""
    path = write_csv(tmp_path / "e.csv", valid_rows(8, with_finish=False), ENTRY_COLUMNS)
    p = run("predict", path)
    assert p.returncode == 0, p.stderr
    assert "期待値" not in p.stdout and "テスト01" in p.stdout


def test_predict_empty_template_is_input_error():
    """IT-04 未入力の出走表枠では、トレースバックなしで入力エラー（終了コード1）。"""
    p = run("predict", ROOT / "data" / "2026" / "entries.csv")
    assert p.returncode == 1
    assert "入力エラー" in p.stderr and "Traceback" not in p.stderr


def test_predict_non_numeric_is_input_error(tmp_path):
    """IT-05 数値でない値があれば入力エラー（終了コード1）。"""
    rows = valid_rows(4, with_finish=False)
    rows[0]["ability_index"] = "強い"
    p = run("predict", write_csv(tmp_path / "e.csv", rows, ENTRY_COLUMNS))
    assert p.returncode == 1
    assert "入力エラー" in p.stderr and "Traceback" not in p.stderr


def test_predict_uses_given_config(tmp_path):
    """IT-06 --config で渡した重みが使われる（能力だけ → 能力指数の順）。"""
    cfg = load_config(CONFIG_PATH)
    cfg["weights"] = {k: 0.0 for k in FACTORS} | {"ability": 1.0}
    conf = tmp_path / "w.json"
    conf.write_text(json.dumps(cfg), encoding="utf-8")
    rows = valid_rows(6, with_finish=False)
    for r in rows:
        # 能力指数だけ馬番1が最高。他の列（位置取り・持続力など）は馬番6が有利になるよう逆順にする
        r["ability_index"] = 110 - int(r["umaban"])
        r["early_pos"], r["late_rank_avg"] = round(1 - float(r["early_pos"]), 2), 7 - int(r["umaban"])
    p = run("predict", write_csv(tmp_path / "e.csv", rows, ENTRY_COLUMNS), "--config", conf)
    assert p.returncode == 0, p.stderr
    first = next(ln for ln in p.stdout.splitlines() if ln.startswith("◎"))
    assert "テスト01" in first


def test_predict_is_deterministic():
    """IT-07 同じ入力なら出力が完全に一致する。"""
    assert run("predict", SAMPLE_ENTRIES, "--detail").stdout == run("predict", SAMPLE_ENTRIES, "--detail").stdout


# ---------------------------------------------------------------- arima-backtest

def test_backtest_sample():
    """IT-08 架空の過去データで成績表が出る（12レース）。"""
    p = run("backtest", SAMPLE_HISTORY)
    assert p.returncode == 0, p.stderr
    assert "◎勝率" in p.stdout and "/12" in p.stdout
    assert p.stdout.count("sample_20") == 12


def test_backtest_tune_writes_usable_config(tmp_path):
    """IT-09 --tune --out で調整した重みを保存し、それで予想できる。結果は毎回同じ。"""
    out1, out2 = tmp_path / "t1.json", tmp_path / "t2.json"
    p = run("backtest", SAMPLE_HISTORY, "--tune", "--out", out1)
    assert p.returncode == 0, p.stderr
    assert "leave-one-year-out" in p.stdout and "保存しました" in p.stdout

    tuned = json.loads(out1.read_text(encoding="utf-8"))
    assert set(tuned["weights"]) == set(FACTORS)
    assert all(v >= 0 for v in tuned["weights"].values())
    assert tuned["params"]["temperature"] > 0

    assert run("backtest", SAMPLE_HISTORY, "--tune", "--out", out2).returncode == 0
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")

    p = run("predict", SAMPLE_ENTRIES, "--config", out1)
    assert p.returncode == 0, p.stderr


def test_backtest_only_templates_exits_with_message(tmp_path):
    """IT-10 未入力の枠しかなければ、説明を出して終了（終了コード 0 以外）。"""
    assert run("template", "2020-2021", "--out", tmp_path).returncode == 0
    p = run("backtest", tmp_path, "--config", CONFIG_PATH)
    assert p.returncode != 0
    assert "入力済みの CSV がまだありません" in p.stderr
    assert "Traceback" not in p.stderr


def test_backtest_tune_needs_three_races(tmp_path):
    """IT-11 --tune は 3 レース未満だと実行しない。"""
    for name in ("sample_2014.csv", "sample_2015.csv"):
        shutil.copy(SAMPLE_HISTORY / name, tmp_path / name)
    p = run("backtest", tmp_path, "--tune", "--config", CONFIG_PATH)
    assert p.returncode != 0
    assert "3 レース以上" in p.stderr


# ---------------------------------------------------------------- 入力枠 → 入力 → チェック → 検証

def test_workflow_template_fill_check_backtest(tmp_path):
    """IT-12 枠作成 → チェック → 入力 → チェック → バックテストの一連の流れ。"""
    hist = tmp_path / "history"

    # 1. 枠を作る。もう一度作っても上書きしない
    p = run("template", "2019-2023", "--out", hist)
    assert p.returncode == 0 and p.stdout.count("作成") == 5
    assert run("template", "2019-2023", "--out", hist).stdout.count("スキップ") == 5

    # 2. 未入力のチェックは OK
    p = run("check", hist)
    assert p.returncode == 0 and p.stdout.count("未入力") == 5

    # 3. 3 年分だけ入力（架空サンプルの中身を写す）
    for year, src in zip((2019, 2020, 2021), ("sample_2014", "sample_2015", "sample_2016")):
        shutil.copy(SAMPLE_HISTORY / f"{src}.csv", hist / f"arima_{year}.csv")
    p = run("check", hist)
    assert p.returncode == 0, p.stdout
    assert p.stdout.count("16頭") == 3

    # 4. バックテストは入力済みの 3 年だけを使い、未入力の 2 年は除外する
    p = run("backtest", hist, "--tune", "--config", CONFIG_PATH)
    assert p.returncode == 0, p.stderr
    assert "arima_2022.csv" in p.stdout and "arima_2023.csv" in p.stdout  # 除外の表示
    assert "/3" in p.stdout

    # 5. 入力ミスを入れるとチェックが NG（終了コード1）
    broken = (hist / "arima_2021.csv").read_text(encoding="utf-8").replace(",1,", ",2,", 1)
    (hist / "arima_2021.csv").write_text(broken, encoding="utf-8")
    p = run("check", hist)
    assert p.returncode == 1 and "NG" in p.stdout


def test_template_entries_default_location(tmp_path):
    """IT-13 --entries は data/<年>/entries.csv に finish 列なしの枠を作る。"""
    p = run("template", "2027", "--entries", cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    path = tmp_path / "data" / "2027" / "entries.csv"
    header = path.read_text(encoding="utf-8-sig").splitlines()[0]
    assert header == ",".join(ENTRY_COLUMNS)


def test_check_reports_missing_path(tmp_path):
    """IT-14 CSV が見つからなければ終了コード1。"""
    p = run("check", tmp_path)
    assert p.returncode == 1 and "見つかりません" in p.stderr


def test_console_scripts_are_registered():
    """IT-15 uv run で使う 5 つのコマンドがパッケージに登録されている。"""
    eps = {ep.name: ep.value for ep in entry_points(group="console_scripts")}
    assert eps.get("arima-predict") == "arima.predict:main"
    assert eps.get("arima-backtest") == "arima.backtest:main"
    assert eps.get("arima-template") == "arima.template:template_main"
    assert eps.get("arima-check") == "arima.template:check_main"
    assert eps.get("arima-bets") == "arima.advise:main"


# ---------------------------------------------------------------- arima-bets

SAMPLE_ODDS = SAMPLE_DIR / "odds.csv"
PLAN_SHORTS = ("堅実", "バランス", "高配当", "期待値", "見送り")


def test_bets_sample_with_html(tmp_path):
    """IT-16 架空サンプルで 5 つの選択肢を表示し、HTML を保存する。"""
    out = tmp_path / "r" / "bets.html"
    p = run("bets", SAMPLE_ENTRIES, "--budget", "10000", "--html", out)
    assert p.returncode == 0, p.stderr
    assert "予算 10,000 円" in p.stdout and "単勝オッズからの推定" in p.stdout
    assert all(s in p.stdout for s in PLAN_SHORTS)
    assert "三連複 ボックス" in p.stdout and "三連単 フォーメーション" in p.stdout
    html = out.read_text(encoding="utf-8")
    assert "選択肢の比較" in html and html.count('class="card"') == 5
    assert "HTML を保存しました" in p.stdout


def test_bets_budget_is_respected():
    """IT-17 どの選択肢も予算（100 円単位に切り捨て）を超えない。"""
    p = run("bets", SAMPLE_ENTRIES, "--budget", "3050")
    assert p.returncode == 0, p.stderr
    totals = [int(m.replace(",", "")) for m in re.findall(r"合計 ([\d,]+) 円", p.stdout)]
    assert totals and all(t <= 3000 for t in totals)


def test_bets_with_odds_table():
    """IT-18 オッズ表を渡すと、そのオッズが使われる（表示がオッズ表モードになる）。"""
    p = run("bets", SAMPLE_ENTRIES, "--odds", SAMPLE_ODDS)
    assert p.returncode == 0, p.stderr
    assert "オッズ表の実際のオッズ" in p.stdout


def test_bets_without_odds(tmp_path):
    """IT-19 オッズがなければ期待値重視は作れないと表示し、他の選択肢は出す。"""
    path = write_csv(tmp_path / "e.csv", valid_rows(10, with_finish=False), ENTRY_COLUMNS)
    p = run("bets", path, "--html", tmp_path / "b.html")
    assert p.returncode == 0, p.stderr
    assert "オッズなし" in p.stdout and "オッズがないため作れません" in p.stdout
    assert "必要オッズ" in (tmp_path / "b.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("args, message", [
    (["--odds", "BAD"], "入力エラー"),
    (["--budget", "50"], "100 円以上"),
])
def test_bets_input_errors(tmp_path, args, message):
    """IT-20 壊れたオッズ表・少なすぎる予算は、トレースバックなしで入力エラー（終了コード1）。"""
    if "BAD" in args:
        bad = tmp_path / "o.csv"
        bad.write_text("type,combo,odds\n枠連,1-2,10\n", encoding="utf-8")
        args = ["--odds", bad]
    p = run("bets", SAMPLE_ENTRIES, *args)
    assert p.returncode == 1 and message in p.stderr and "Traceback" not in p.stderr


def test_bets_is_deterministic(tmp_path):
    """IT-21 同じ入力なら、ターミナル出力も HTML も完全に一致する。"""
    a, b = run("bets", SAMPLE_ENTRIES, "--html", tmp_path / "a.html"), run("bets", SAMPLE_ENTRIES, "--html", tmp_path / "b.html")
    assert a.stdout.replace("a.html", "") == b.stdout.replace("b.html", "")
    assert (tmp_path / "a.html").read_bytes() == (tmp_path / "b.html").read_bytes()
