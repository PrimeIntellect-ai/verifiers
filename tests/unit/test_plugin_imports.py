import pytest

from verifiers.v1.utils.loaders import import_taskset


def test_taskset_missing_dependency(tmp_path, monkeypatch):
    (tmp_path / "local_sql_taskset.py").write_text("import absent_sql_driver\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="absent_sql_driver") as error:
        import_taskset("local-sql-taskset")
    assert error.value.name == "absent_sql_driver"


def test_missing_taskset_has_install_hint():
    with pytest.raises(ModuleNotFoundError, match="must already be installed"):
        import_taskset("absent-sql-taskset")
