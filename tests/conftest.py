import pytest

from adb.catalog import Catalog
from adb.config import Paths
from adb.convert import convert_database
from adb.db import Database
from adb.demo import DB_ID, build_demo
from adb.tools import Toolbox


@pytest.fixture(scope="session")
def paths(tmp_path_factory) -> Paths:
    p = Paths(tmp_path_factory.mktemp("data"))
    build_demo(p)
    convert_database(p, DB_ID, "plain")
    convert_database(p, DB_ID, "opaque")
    return p


@pytest.fixture()
def toolbox(paths):
    db = Database(paths.duckdb(DB_ID), timeout_s=5)
    yield Toolbox(db, Catalog.load(paths.meta(DB_ID)), max_rows=10)
    db.close()
