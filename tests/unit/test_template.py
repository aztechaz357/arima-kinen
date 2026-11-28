"""arima/template.py の単体テスト（テスト設計書 UT-T-xx）。"""
from __future__ import annotations

import csv

import pytest

from arima.template import (
    ENTRY_COLUMNS, HISTORY_COLUMNS, ROWS, check_file, parse_years, write_template,
)
from tests.conftest import valid_rows, write_csv


# ---------------------------------------------------------------- parse_years

@pytest.mark.parametrize("spec, expected", [
    ("2026", [2026]),
    ("2016-2018", [2016, 2017, 2018]),
    ("2019,2021", [2019, 2021]),
    ("2014-2015,2020", [2014, 2015, 2020]),
])
def test_parse_years(spec, expected):
    """UT-T-01 単年・範囲・カンマ区切り・その組み合わせを解釈する。"""
    assert parse_years(spec) == expected


def test_parse_years_invalid():
    """UT-T-02 数値でない指定は ValueError。"""
    with pytest.raises(ValueError):
        parse_years("abc")


# ---------------------------------------------------------------- write_template

def test_write_template_creates_form(tmp_path):
    """UT-T-03 BOM 付き・ヘッダ + 馬番 1〜16 の行を作る。"""
    path = tmp_path / "sub" / "arima_2020.csv"
    assert write_template(path, HISTORY_COLUMNS, force=False) is True
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == HISTORY_COLUMNS
    assert [r[1] for r in rows[1:]] == [str(i) for i in range(1, ROWS + 1)]
    assert all(r[0] == "" and len(r) == len(HISTORY_COLUMNS) for r in rows[1:])


def test_write_template_does_not_overwrite(tmp_path):
    """UT-T-04 既存ファイルは上書きしない（入力済みデータを守る）。"""
    path = tmp_path / "a.csv"
    path.write_text("入力済み", encoding="utf-8")
    assert write_template(path, HISTORY_COLUMNS, force=False) is False
    assert path.read_text(encoding="utf-8") == "入力済み"


def test_write_template_force_overwrites(tmp_path):
    """UT-T-05 --force なら上書きする。"""
    path = tmp_path / "a.csv"
    path.write_text("古い", encoding="utf-8")
    assert write_template(path, ENTRY_COLUMNS, force=True) is True
    assert path.read_text(encoding="utf-8-sig").startswith(",".join(ENTRY_COLUMNS))


# ---------------------------------------------------------------- check_file

def problems_of(tmp_path, rows, columns=HISTORY_COLUMNS):
    return check_file(write_csv(tmp_path / "c.csv", rows, columns))


def test_check_valid_file(tmp_path):
    """UT-T-06 正しいファイルは問題なし。頭数と入力率を表示する。"""
    status, problems = problems_of(tmp_path, valid_rows(8))
    assert problems == []
    assert "8頭" in status and "100%" in status


def test_check_unfilled_template(tmp_path):
    """UT-T-07 未入力の枠は「未入力」で問題なし。"""
    path = tmp_path / "t.csv"
    write_template(path, HISTORY_COLUMNS, force=False)
    assert check_file(path) == ("未入力", [])


def test_check_entries_without_finish_column(tmp_path):
    """UT-T-08 出走表（finish 列なし）には着順のチェックをしない。"""
    status, problems = problems_of(tmp_path, valid_rows(8, with_finish=False), ENTRY_COLUMNS)
    assert problems == []


def test_check_fill_rate(tmp_path):
    """UT-T-09 主要列の入力率 = 入力済みセル ÷ (頭数 × 主要列数)。"""
    rows = valid_rows(4)
    for r in rows:
        r["late_rank_avg"] = ""  # 主要7列のうち1列が空 → 6/7 = 86%
    status, _ = problems_of(tmp_path, rows)
    assert "86%" in status


def test_check_missing_columns(tmp_path):
    """UT-T-10 必要な列がなければ列名を挙げて報告する。"""
    cols = [c for c in HISTORY_COLUMNS if c not in ("early_pos", "odds")]
    _, problems = problems_of(tmp_path, valid_rows(4), cols)
    assert any("列が足りない" in p and "early_pos" in p and "odds" in p for p in problems)


def _mutate(i, **kw):
    rows = valid_rows(6)
    rows[i].update(kw)
    return rows


@pytest.mark.parametrize("rows, message", [
    (_mutate(2, umaban=1), "馬番が重複: 1"),
    (_mutate(0, early_pos=1.5), "early_pos は 0〜1"),
    (_mutate(0, early_pos=-0.1), "early_pos は 0〜1"),
    (_mutate(0, jockey_top3_rate=35), "jockey_top3_rate は 0〜1"),
    (_mutate(0, nakayama_starts=2, nakayama_top3=3), "nakayama_top3 が nakayama_starts より多い"),
    (_mutate(1, ability_index="abc"), "ability_index が数値でない"),
    (_mutate(1, early_pos="速い"), "early_pos が数値でない"),
    (_mutate(1, finish=1), "1着の馬が 2 頭"),
    (_mutate(0, finish=5), "1着の馬が 0 頭"),
    (_mutate(5, finish=5), "着順が重複: 5"),
    (_mutate(5, finish=""), "着順が空欄の馬が 1 頭"),
])
def test_check_detects_problem(tmp_path, rows, message):
    """UT-T-11 入力ミスを検出してメッセージで知らせる。"""
    _, problems = problems_of(tmp_path, rows)
    assert any(message in p for p in problems), problems


def test_check_no_finish_at_all(tmp_path):
    """UT-T-12 過去データなのに着順が 1 つもなければ知らせる。"""
    rows = valid_rows(6)
    for r in rows:
        r["finish"] = ""
    _, problems = problems_of(tmp_path, rows)
    assert any("finish（着順）が未入力" in p for p in problems)


@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0])
def test_check_early_pos_boundaries_ok(tmp_path, value):
    """UT-T-13 early_pos の境界値 0 と 1 は正常。"""
    _, problems = problems_of(tmp_path, _mutate(0, early_pos=value))
    assert problems == []


def test_check_dash_means_blank(tmp_path):
    """UT-T-14 '-' は空欄扱いで、数値エラーにしない。"""
    _, problems = problems_of(tmp_path, _mutate(0, pedigree_score="-", odds="-"))
    assert problems == []
