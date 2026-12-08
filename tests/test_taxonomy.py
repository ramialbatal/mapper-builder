from __future__ import annotations

import json

import pytest

from taxomap_core.tabular import read_records
from taxomap_core.taxonomy import FieldMapping, Taxonomy, guess_columns, ingest_records, profile
from taxomap_core.util import TaxomapError, match_key


def test_parent_links_build_paths_levels_and_leaves():
    records = [
        {"id": "1", "name": "Root", "parent": ""},
        {"id": "1.1", "name": "Child", "parent": "1"},
        {"id": "1.1.1", "name": "Grandchild", "parent": "1.1"},
    ]
    concepts, _ = ingest_records(records, FieldMapping(id="id", label="name", parent="parent"))
    by_id = {c["id"]: c for c in concepts}
    assert by_id["1.1.1"]["path"] == ["Root", "Child", "Grandchild"]
    assert by_id["1.1.1"]["level"] == 3
    assert by_id["1.1.1"]["is_leaf"] and not by_id["1"]["is_leaf"]


def test_path_column_derives_label_and_parent():
    records = [
        {"path": "Animals"},
        {"path": "Animals > Pets"},
        {"path": "Animals > Pets > Cat food"},
    ]
    concepts, notes = ingest_records(records, FieldMapping(path="path", path_sep=">"))
    labels = {c["label"]: c for c in concepts}
    assert labels["Cat food"]["path"] == ["Animals", "Pets", "Cat food"]
    assert labels["Cat food"]["parent_id"] == labels["Pets"]["id"]
    assert labels["Cat food"]["is_leaf"] and not labels["Pets"]["is_leaf"]
    assert any("ids were generated" in note for note in notes)


def test_level_columns_wide_format():
    records = [{"l1": "Food", "l2": "Fruit", "l3": "Apple", "code": "F1"},
               {"l1": "Food", "l2": "Fruit", "l3": "", "code": "F0"}]
    concepts, _ = ingest_records(records, FieldMapping(id="code", level_cols=["l1", "l2", "l3"]))
    by_id = {c["id"]: c for c in concepts}
    assert by_id["F1"]["label"] == "Apple" and by_id["F1"]["path"] == ["Food", "Fruit", "Apple"]
    assert by_id["F0"]["label"] == "Fruit"
    assert by_id["F1"]["parent_id"] == "F0"


def test_long_format_rows_merge_into_synonyms():
    records = [
        {"code": "X", "term": "Myocardial infarction"},
        {"code": "X", "term": "Heart attack"},
        {"code": "X", "term": "heart attack"},
    ]
    concepts, notes = ingest_records(records, FieldMapping(id="code", label="term"))
    assert len(concepts) == 1
    assert concepts[0]["synonyms"] == ["Heart attack"]
    assert any("merged" in note for note in notes)


def test_synonyms_accept_separator_json_list_and_dedupe():
    records = [{"id": "1", "name": "Car", "syn": "automobile| Car |motor car"},
               {"id": "2", "name": "Bike", "syn": '["bicycle", "cycle"]'}]
    concepts, _ = ingest_records(records, FieldMapping(id="id", label="name", synonyms=["syn"]))
    assert concepts[0]["synonyms"] == ["automobile", "motor car"]
    assert concepts[1]["synonyms"] == ["bicycle", "cycle"]


def test_missing_column_is_a_clear_error():
    with pytest.raises(TaxomapError, match="not found"):
        ingest_records([{"a": 1}], FieldMapping(id="nope", label="a"))


def test_orphan_parent_and_cycle_do_not_crash():
    records = [{"id": "a", "name": "A", "parent": "zzz"}, {"id": "b", "name": "B", "parent": "c"},
               {"id": "c", "name": "C", "parent": "b"}]
    concepts, notes = ingest_records(records, FieldMapping(id="id", label="name", parent="parent"))
    assert len(concepts) == 3
    assert any("does not exist" in n for n in notes) and any("cycle" in n for n in notes)


def test_rows_multi_single_and_targets(project):
    taxonomy = Taxonomy.load(project / "taxonomy.jsonl")
    rep = {"mode": "multi", "include": ["label", "synonyms", "definition", "path"], "max_chars": 2000}
    multi = taxonomy.rows(rep)
    kinds = {r["kind"] for r in multi}
    assert kinds == {"label", "synonym", "full"}
    assert len({r["row_id"] for r in multi}) == len(multi)
    single = taxonomy.rows({**rep, "mode": "single"})
    assert len(single) == len(taxonomy)
    leaves = taxonomy.rows(rep, "leaves")
    assert {r["concept_id"] for r in leaves} == {c["id"] for c in taxonomy.concepts.values() if c["is_leaf"]}
    level1 = taxonomy.rows(rep, {"levels": [1]})
    assert {r["concept_id"] for r in level1} == {"A", "B", "C", "D"}


def test_card_contains_definition_and_parent_path(project):
    taxonomy = Taxonomy.load(project / "taxonomy.jsonl")
    card = taxonomy.card("A.1")
    assert card.startswith("Python programming")
    assert "Also known as: Python" in card and "Category: Programming" in card


def test_relation_for_error_analysis(project):
    taxonomy = Taxonomy.load(project / "taxonomy.jsonl")
    assert taxonomy.relation("A", "A.1") == "ancestor"
    assert taxonomy.relation("A.1", "A") == "descendant"
    assert taxonomy.relation("A.1", "A.2") == "sibling"
    assert taxonomy.relation("A.1", "D.1") == "unrelated"


def test_profile_flags_sparse_and_duplicate_labels():
    taxonomy = Taxonomy([{"id": "1", "label": "General"}, {"id": "2", "label": "general"},
                         {"id": "3", "label": "Other"}])
    info = profile(taxonomy)
    assert info["duplicate_label_groups"] == 1
    assert any("Labels only" in a for a in info["advice"])


def test_guess_columns(project):
    from conftest import EXAMPLE

    info = guess_columns(read_records(EXAMPLE / "taxonomy.csv"))
    assert info["guesses"]["id"] == "code"
    assert info["guesses"]["label"] == "name"
    assert info["guesses"]["synonyms"] == "alt_names"
    assert info["guesses"]["parent"] == "parent_code"
    assert info["separators"]["synonyms"] == "|"


def test_match_key_normalisation():
    assert match_key("Type-2  Diabetès ") == match_key("type 2 diabetes")
    assert match_key("Diabetès", strip_accents=False) != match_key("diabetes", strip_accents=False)


def test_read_records_formats(tmp_path):
    (tmp_path / "a.tsv").write_text("x\ty\n1\thello\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text('{"x": 1}\n\n{"x": 2}\n', encoding="utf-8")
    (tmp_path / "c.json").write_text(json.dumps({"data": {"items": [{"x": 1}]}}), encoding="utf-8")
    (tmp_path / "d.txt").write_text("one\n\ntwo\n", encoding="utf-8")
    (tmp_path / "e.csv").write_text("x;y\n1;caf\xe9\n", encoding="cp1252")
    assert read_records(tmp_path / "a.tsv") == [{"x": "1", "y": "hello"}]
    assert len(read_records(tmp_path / "b.jsonl")) == 2
    assert read_records(tmp_path / "c.json", records_path="data.items") == [{"x": 1}]
    assert read_records(tmp_path / "d.txt") == [{"text": "one"}, {"text": "two"}]
    assert read_records(tmp_path / "e.csv") == [{"x": "1", "y": "café"}]
    with pytest.raises(TaxomapError, match="Unsupported"):
        (tmp_path / "f.rdf").write_text("x")
        read_records(tmp_path / "f.rdf")


def test_coded_text_lines_split_into_id_and_path(tmp_path):
    source = tmp_path / "categories.txt"
    source.write_text(
        "# Some_Taxonomy_Version: 2021-09-21\n"
        "1 - Animals & Pet Supplies\n"
        "3237 - Animals & Pet Supplies > Live Animals\n"
        "2 - Animals & Pet Supplies > Pet Supplies\n"
        "3 - Animals & Pet Supplies > Pet Supplies > Bird Supplies\n",
        encoding="utf-8",
    )
    records = read_records(source)
    assert len(records) == 4  # the leading comment line is dropped
    assert records[1] == {
        "text": "3237 - Animals & Pet Supplies > Live Animals",
        "id": "3237",
        "path": "Animals & Pet Supplies > Live Animals",
    }
    info = guess_columns(records)
    assert info["guesses"]["id"] == "id" and info["guesses"]["path"] == "path"
    concepts, _ = ingest_records(records, FieldMapping(id="id", path="path", path_sep=">"))
    by_id = {c["id"]: c for c in concepts}
    assert by_id["3"]["label"] == "Bird Supplies" and by_id["3"]["parent_id"] == "2"


def test_coded_text_lines_flat_codes_get_a_label(tmp_path):
    source = tmp_path / "codes.txt"
    source.write_text("A00: Cholera\nA01: Typhoid and paratyphoid fevers\nA02\tOther salmonella infections\n")
    records = read_records(source)
    assert [r["id"] for r in records] == ["A00", "A01", "A02"]
    assert records[2]["label"] == "Other salmonella infections"


def test_plain_text_lines_stay_single_column(tmp_path):
    source = tmp_path / "inputs.txt"
    source.write_text("team leadership\n#hashtag marketing\nwelding - MIG and TIG\npython\n")
    records = read_records(source)
    assert records == [
        {"text": "team leadership"},
        {"text": "#hashtag marketing"},
        {"text": "welding - MIG and TIG"},
        {"text": "python"},
    ]


def test_fetch_source_downloads_once_and_reports_failures(tmp_path, mock_api):
    from taxomap_core.tabular import fetch_source

    local = tmp_path / "local.csv"
    local.write_text("id,label\n1,A\n")
    assert fetch_source(local, tmp_path / "sources") == local

    url = mock_api.url + "/files/taxonomy.csv"
    first = fetch_source(url, tmp_path / "sources")
    assert first.parent == tmp_path / "sources" and first.name.endswith("-taxonomy.csv")
    assert len(read_records(first)) == 18
    assert fetch_source(url, tmp_path / "sources") == first
    assert sum(1 for r in mock_api.requests if r["path"].endswith("/files/taxonomy.csv")) == 1

    with pytest.raises(TaxomapError, match="Could not download"):
        fetch_source(mock_api.url + "/nope/missing.csv", tmp_path / "sources")
    assert not list((tmp_path / "sources").glob("*missing.csv"))


def test_a_grouping_column_does_not_become_a_parent_concept():
    # "family" only groups the entries: no row stands for the family itself.
    records = [{"code": "1", "family": "Fruit", "name": "Apple"},
               {"code": "2", "family": "Fruit", "name": "Pear"},
               {"code": "3", "family": "Dairy", "name": "Milk"}]
    concepts, _ = ingest_records(records, FieldMapping(id="code", label="name", level_cols=["family"]))
    by_id = {c["id"]: c for c in concepts}
    assert all(c["parent_id"] is None and c["is_leaf"] and c["level"] == 2 for c in concepts)
    assert by_id["1"]["path"] == ["Fruit", "Apple"] and by_id["2"]["path"] == ["Fruit", "Pear"]

    # When a row does stand for the group, the others hang under it.
    records.append({"code": "F", "family": "", "name": "Fruit"})
    concepts, _ = ingest_records(records, FieldMapping(id="code", label="name", level_cols=["family"]))
    by_id = {c["id"]: c for c in concepts}
    assert by_id["1"]["parent_id"] == "F" and by_id["2"]["parent_id"] == "F" and by_id["3"]["parent_id"] is None
    assert by_id["F"]["is_leaf"] is False and by_id["1"]["is_leaf"] is True


def test_add_synonyms_merges_without_touching_the_source():
    from taxomap_core.taxonomy import add_synonyms

    concepts, _ = ingest_records([{"id": "1", "label": "Sport Utility Vehicle"}, {"id": "2", "label": "Sedan"}],
                                 FieldMapping(id="id", label="label"))
    outcome = add_synonyms(concepts, [{"id": "1", "synonyms": "SUV|4x4| suv |Sport utility vehicle"},
                                      {"id": "9", "synonyms": "ghost"}, {"id": "2", "synonyms": ""}])
    assert outcome == {"added": 2, "concepts": 1, "unknown_ids": ["9"]}
    assert concepts[0]["synonyms"] == ["SUV", "4x4"] and concepts[1]["synonyms"] == []
    with pytest.raises(TaxomapError, match="needs the columns 'id' and 'synonyms'"):
        add_synonyms(concepts, [{"code": "1", "names": "x"}])


def test_ingest_synonyms_file_and_inspect_download_location(tmp_path, mock_api, monkeypatch, capsys):
    import taxomap

    listing = tmp_path / "codes.txt"
    listing.write_text("Sport Utility Vehicle\nSedan\nPickup truck\n", encoding="utf-8")
    extra = tmp_path / "extra.csv"
    out = tmp_path / "taxonomy.jsonl"
    assert taxomap.main(["ingest", "--source", str(listing), "--output", str(out), "--label-col", "text"]) == 0
    capsys.readouterr()
    ids = {json.loads(line)["label"]: json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()}
    extra.write_text(f"id,synonyms\n{ids['Sedan']},saloon|4-door\nnope,zzz\n", encoding="utf-8")
    assert taxomap.main(["ingest", "--source", str(listing), "--output", str(out), "--label-col", "text",
                         "--synonyms-file", str(extra)]) == 0
    text = capsys.readouterr().out
    assert "Added 2 synonyms to 1 concepts from extra.csv" in text and "1 ids in that file are not in the taxonomy" in text
    sedan = next(json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if '"Sedan"' in line)
    assert sedan["synonyms"] == ["saloon", "4-door"]
    assert listing.read_text(encoding="utf-8") == "Sport Utility Vehicle\nSedan\nPickup truck\n"

    # inspect on a URL must not drop files into whatever folder the user happens to be in.
    workdir = tmp_path / "somewhere"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    assert taxomap.main(["inspect", mock_api.url + "/files/taxonomy.csv"]) == 0
    assert "ignore this for input or gold files" in capsys.readouterr().out
    assert list(workdir.iterdir()) == []
    project = tmp_path / "proj"
    assert taxomap.main(["init", "--dir", str(project)]) == 0
    assert taxomap.main(["inspect", mock_api.url + "/files/taxonomy.csv", "-c", str(project)]) == 0
    assert [p.name.endswith("-taxonomy.csv") for p in (project / "sources").iterdir()] == [True]
