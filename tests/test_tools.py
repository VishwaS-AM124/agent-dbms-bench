def test_raw_sql_success_and_raw_error(toolbox):
    out = toolbox.run_sql_raw("SELECT County, count(*) AS n FROM schools GROUP BY 1 ORDER BY 1")
    assert out.startswith("3 rows") and "Alameda | 12" in out
    err = toolbox.run_sql_raw("SELECT Countyy FROM schools")
    assert err.startswith("Error: Binder Error") and "Diagnosis" not in err


def test_database_is_read_only_and_sandboxed(toolbox):
    assert toolbox.run_sql_raw("CREATE TABLE x (a INT)").startswith("Error")
    assert toolbox.run_sql_raw("COPY schools TO 'leak.csv'").startswith("Error")
    assert toolbox.run_sql_raw("SET enable_external_access = true").startswith("Error")


def test_feedback_unknown_column_points_to_other_table(toolbox):
    out = toolbox.run_sql_feedback("SELECT AvgScrMath FROM schools")
    assert "Diagnosis" in out
    assert 'exists in table "satscores"' in out and "not in your FROM clause" in out


def test_feedback_sqlite_habits(toolbox):
    assert "CASE WHEN" in toolbox.run_sql_feedback("SELECT IIF(Charter = 1, 'yes', 'no') FROM schools")
    assert "LIMIT n OFFSET m" in toolbox.run_sql_feedback("SELECT School FROM schools LIMIT 0, 5")
    out = toolbox.run_sql_feedback("SELECT strftime('%Y', \"Academic Year\") FROM frpm")
    assert "Diagnosis" in out and "CAST(col AS DATE)" in out
    assert "current_date" in toolbox.run_sql_feedback("SELECT date('now')")


def test_feedback_empty_result_finds_bad_literal(toolbox):
    out = toolbox.run_sql_feedback("SELECT School FROM schools WHERE County = 'alameda' AND Charter = 1")
    assert out.startswith("0 rows")
    assert "Without the condition `County = 'alameda'`" in out
    assert "never occurs" in out and "'Alameda'" in out


def test_feedback_aggregate_over_zero_rows(toolbox):
    out = toolbox.run_sql_feedback("SELECT count(*) FROM schools WHERE City = 'San Jose'")
    assert "aggregate ran over 0 input rows" in out
    assert "never occurs" in out


def test_feedback_cross_product_warning(toolbox):
    out = toolbox.run_sql_feedback("SELECT count(*) FROM schools, frpm")
    assert "CROSS_PRODUCT" in out


def test_feedback_timeout(toolbox):
    toolbox.db.timeout_s = 0.3
    out = toolbox.run_sql_feedback("SELECT count(*) FROM range(100000000000) a")
    assert "time limit" in out


def test_explain(toolbox):
    out = toolbox.explain_query("SELECT * FROM schools s JOIN frpm f ON s.CDSCode = f.CDSCode WHERE s.County = 'Fresno'")
    assert "HASH_JOIN" in out and "SEQ_SCAN" in out and "rows" in out


def test_discovery_tools(toolbox):
    assert "schools (36 rows" in toolbox.list_tables()
    d = toolbox.describe_table("SATSCORES")
    assert "Foreign keys: cds -> schools.CDSCode" in d and "average SAT math score" in d
    assert '"frpm"."Free Meal Count (K-12)"' in toolbox.search_schema("free meal")
    v = toolbox.search_values("oakland")
    assert '"schools"."City"' in v and "(exact match)" in v
    j = toolbox.join_hints("frpm", "satscores")
    assert 'JOIN "schools"' in j and 'JOIN "satscores"' in j
    assert "Did you mean" in toolbox.describe_table("school")
