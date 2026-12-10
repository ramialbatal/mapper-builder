"""`profile` points at the fields worth standardising."""
from __future__ import annotations

import json

from conftest import run
from taxomap_core.profile import profile_columns

RECEIPTS = [
    {"id": "1", "store": "Tesco Metro", "item": "SEMI SKMD MLK 2PT", "price": "1.15", "note": ""},
    {"id": "2", "store": "tesco metro", "item": "Semi skimmed milk 2 pints", "price": "1.15", "note": ""},
    {"id": "3", "store": "Aldi", "item": "Loo roll 9pk", "price": "3.49", "note": ""},
    {"id": "4", "store": "Aldi", "item": "Toilet tissue 9 rolls", "price": "3.49", "note": ""},
    {"id": "5", "store": "Lidl", "item": "bananas loose", "price": "0.80", "note": ""},
    {"id": "6", "store": "Lidl", "item": "BANANAS LOOSE", "price": "0.82",
     "note": "Customer asked whether the bananas were fair trade and came back later to buy more of them."},
]


def test_names_with_variants_are_suggested_ids_numbers_and_notes_are_not():
    by_column = {c["column"]: c for c in profile_columns(RECEIPTS)}
    assert by_column["item"]["suggest"] and by_column["store"]["suggest"]
    assert by_column["item"]["distinct"] == 6 and by_column["item"]["distinct_ignoring_case_and_punctuation"] == 5
    assert by_column["item"]["variant_examples"] == ["bananas loose / BANANAS LOOSE"]
    assert not by_column["id"]["suggest"] and "numbers" in by_column["id"]["reason"]
    assert not by_column["price"]["suggest"]
    assert not by_column["note"]["suggest"] and "free text" in by_column["note"]["reason"]
    assert [c["column"] for c in profile_columns(RECEIPTS)][:2] == ["item", "store"]


def test_few_values_without_variants_are_not_suggested():
    rows = [{"size": s} for s in ["small", "medium", "large", "small"]]
    assert not profile_columns(rows)[0]["suggest"]


def test_profile_command(tmp_path, capsys):
    path = tmp_path / "receipts.csv"
    path.write_text("id,item,price\n" + "".join(f"{r['id']},{r['item']},{r['price']}\n" for r in RECEIPTS),
                    encoding="utf-8")
    assert run("profile", "--input", str(path), "--json") == 0
    columns = {c["column"]: c for c in json.loads(capsys.readouterr().out)["columns"]}
    assert columns["item"]["suggest"] and not columns["id"]["suggest"]
    assert run("profile", "--input", str(path), "--columns", "item") == 0
    out = capsys.readouterr().out
    assert "| item |" in out and "| id |" not in out and "Offer to standardise" in out
    assert run("profile", "--input", str(path), "--columns", "nope") != 0
