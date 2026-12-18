import datetime as dt
import decimal

from adb.db import Database
from adb.demo import DB_ID, QUESTIONS
from adb.evaluate import gold_result, norm_value, score


def test_norm_value():
    assert norm_value(3) == norm_value(3.0) == norm_value("3") == 3.0
    assert norm_value(decimal.Decimal("0.33333333")) == 0.3333
    assert norm_value(dt.date(2010, 7, 19)) == "2010-07-19"
    assert norm_value(dt.datetime(2010, 7, 19, 19, 12, 12)) == "2010-07-19 19:12:12"
    assert norm_value(None) is None


def test_score_outcomes(paths):
    db = Database(paths.duckdb(DB_ID))
    gold = gold_result(paths.sqlite(DB_ID), QUESTIONS[0][2])
    assert gold == {"ok": True, "rows": [[12.0]]}
    assert score(db, "SELECT count(*) FROM schools WHERE County = 'Alameda'", gold)["correct"]
    assert score(db, "SELECT count(*), 1 FROM schools WHERE County = 'Alameda'", gold)["outcome"] == "wrong_columns"
    assert score(db, "SELECT 1 WHERE false", gold)["outcome"] == "empty_result"
    assert score(db, "SELECT nope FROM schools", gold)["outcome"].startswith("final_sql_error")
    assert score(db, None, gold)["outcome"] == "no_answer"
    db.close()
