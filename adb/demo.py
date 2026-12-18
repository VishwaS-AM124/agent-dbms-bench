"""A tiny BIRD-style database for trying the pipeline offline (also used by the tests).

    python -m adb.demo
    python -m adb.convert --dbs demo_school
    python -m adb.run --name demo --llm mock --questions <DATA_DIR>/bird/demo_questions.jsonl --interfaces sql,full
"""
from __future__ import annotations

import csv
import json
import random
import sqlite3

from .config import Paths, Settings

DB_ID = "demo_school"

QUESTIONS = [
    ("How many schools are in Alameda county?", "",
     "SELECT COUNT(*) FROM schools WHERE County = 'Alameda'", "simple"),
    ("What is the highest K-12 free meal rate among schools in Fresno county?",
     "free meal rate = Free Meal Count (K-12) / Enrollment (K-12)",
     "SELECT MAX(T2.`Free Meal Count (K-12)` / T2.`Enrollment (K-12)`) FROM schools AS T1 "
     "JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode WHERE T1.County = 'Fresno'", "moderate"),
    ("List the names of charter schools that opened after 2010.", "charter school refers to Charter = 1",
     "SELECT School FROM schools WHERE Charter = 1 AND strftime('%Y', OpenDate) > '2010'", "moderate"),
    ("Which school has the highest average math SAT score?", "",
     "SELECT T1.School FROM schools AS T1 JOIN satscores AS T2 ON T1.CDSCode = T2.cds "
     "ORDER BY T2.AvgScrMath DESC LIMIT 1", "simple"),
    ("How many SAT test takers are there in total at schools in the city of Oakland?", "",
     "SELECT SUM(T2.NumTstTakr) FROM schools AS T1 JOIN satscores AS T2 ON T1.CDSCode = T2.cds "
     "WHERE T1.City = 'Oakland'", "simple"),
    ("What is the average K-12 enrollment of schools that opened in 2005?", "",
     "SELECT AVG(T2.`Enrollment (K-12)`) FROM schools AS T1 JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode "
     "WHERE strftime('%Y', T1.OpenDate) = '2005'", "moderate"),
]

DESCRIPTIONS = {
    "schools": [
        ("CDSCode", "CDS code", "unique identifier of the school", "text", ""),
        ("School", "school name", "name of the school", "text", ""),
        ("County", "county", "county where the school is located", "text", ""),
        ("City", "city", "city where the school is located", "text", ""),
        ("OpenDate", "open date", "date the school opened", "date", ""),
        ("Charter", "charter", "whether the school is a charter school", "integer", "1: charter school; 0: not charter"),
    ],
    "frpm": [
        ("CDSCode", "CDS code", "school identifier", "text", ""),
        ("Academic Year", "academic year", "school year of the record", "text", ""),
        ("Enrollment (K-12)", "", "number of students enrolled in kindergarten to grade 12", "real", ""),
        ("Free Meal Count (K-12)", "", "number of K-12 students eligible for free meals", "real",
         "free meal rate = Free Meal Count (K-12) / Enrollment (K-12)"),
    ],
    "satscores": [
        ("cds", "CDS code", "school identifier", "text", ""),
        ("rtype", "record type", "S: school-level record; D: district-level record", "text", ""),
        ("NumTstTakr", "number of test takers", "number of SAT test takers", "integer", ""),
        ("AvgScrMath", "average math score", "average SAT math score", "integer", ""),
    ],
}


def build_demo(paths: Paths) -> None:
    rng = random.Random(7)
    db = paths.sqlite(DB_ID)
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE schools (CDSCode TEXT PRIMARY KEY, School TEXT, County TEXT, City TEXT, OpenDate DATE, Charter INTEGER);
        CREATE TABLE frpm (CDSCode TEXT REFERENCES schools(CDSCode), "Academic Year" TEXT,
                           "Enrollment (K-12)" REAL, "Free Meal Count (K-12)" REAL);
        CREATE TABLE satscores (cds TEXT REFERENCES schools(CDSCode), rtype TEXT, NumTstTakr INTEGER, AvgScrMath INTEGER);
    """)
    places = [("Alameda", "Oakland"), ("Alameda", "Berkeley"), ("Fresno", "Fresno"), ("Fresno", "Clovis"),
              ("Los Angeles", "Pasadena"), ("Los Angeles", "Long Beach")]
    for i in range(36):
        county, city = places[i % len(places)]
        code = f"{1000000 + i * 37:014d}"
        year = 1995 + (i * 7) % 28
        con.execute("INSERT INTO schools VALUES (?,?,?,?,?,?)",
                    (code, f"{city} School {i + 1}", county, city, f"{year}-{1 + i % 12:02d}-{1 + i % 27:02d}", i % 3 == 0))
        enroll = rng.randint(200, 2500)
        con.execute("INSERT INTO frpm VALUES (?,?,?,?)", (code, "2014-2015", float(enroll), float(rng.randint(0, enroll))))
        if i % 4 != 3:
            con.execute("INSERT INTO satscores VALUES (?,?,?,?)", (code, "S", rng.randint(10, 400), rng.randint(380, 690)))
    con.commit()
    con.close()

    ddir = paths.descriptions(DB_ID)
    ddir.mkdir(parents=True, exist_ok=True)
    for table, rows in DESCRIPTIONS.items():
        with open(ddir / f"{table}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["original_column_name", "column_name", "column_description", "data_format", "value_description"])
            w.writerows(rows)

    qfile = paths.bird / "demo_questions.jsonl"
    with open(qfile, "w", encoding="utf-8") as f:
        for i, (q, ev, sql, diff) in enumerate(QUESTIONS):
            f.write(json.dumps({"question_id": 9000 + i, "db_id": DB_ID, "question": q, "evidence": ev,
                                "SQL": sql, "difficulty": diff}) + "\n")


def main() -> None:
    paths = Paths(Settings.from_env().data_dir)
    build_demo(paths)
    print(f"Demo database: {paths.sqlite(DB_ID)}")
    print(f"Demo questions: {paths.bird / 'demo_questions.jsonl'}")
    print("Next: python -m adb.convert --dbs demo_school")


if __name__ == "__main__":
    main()
