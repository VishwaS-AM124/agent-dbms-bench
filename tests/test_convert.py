import json

from adb.db import Database
from adb.demo import DB_ID


def test_types_comments_and_rows(paths):
    con = Database(paths.duckdb(DB_ID)).con
    types = {(t, c): ty for t, c, ty in con.execute(
        "SELECT table_name, column_name, data_type FROM duckdb_columns() WHERE NOT internal").fetchall()}
    assert types[("schools", "OpenDate")] == "DATE"
    assert types[("schools", "Charter")] == "BIGINT"
    assert types[("frpm", "Enrollment (K-12)")] == "DOUBLE"
    assert types[("schools", "CDSCode")] == "VARCHAR"
    comment = con.execute("SELECT comment FROM duckdb_columns() WHERE table_name='frpm' "
                          "AND column_name='Free Meal Count (K-12)'").fetchone()[0]
    assert "free meals" in comment and "free meal rate" in comment
    tcomment = con.execute("SELECT comment FROM duckdb_tables() WHERE table_name='satscores'").fetchone()[0]
    assert "cds -> schools.CDSCode" in tcomment
    assert con.execute("SELECT count(*) FROM schools").fetchone()[0] == 36


def test_meta_foreign_keys_and_profiles(paths):
    meta = json.loads(paths.meta(DB_ID).read_text(encoding="utf-8"))
    fks = meta["tables"]["frpm"]["foreign_keys"]
    assert fks == [{"column": "CDSCode", "ref_table": "schools", "ref_column": "CDSCode"}]
    county = next(c for c in meta["tables"]["schools"]["columns"] if c["name"] == "County")
    assert set(county["profile"]["top_values"]) <= {"Alameda", "Fresno", "Los Angeles"}


def test_opaque_variant_hides_names_keeps_docs(paths):
    meta = json.loads(paths.meta(DB_ID, "opaque").read_text(encoding="utf-8"))
    cols = meta["tables"]["schools"]["columns"]
    assert [c["name"] for c in cols] == ["c1", "c2", "c3", "c4", "c5", "c6"]
    assert cols[2]["description"] == "county where the school is located"
    assert meta["tables"]["frpm"]["foreign_keys"] == [{"column": "c1", "ref_table": "schools", "ref_column": "c1"}]
