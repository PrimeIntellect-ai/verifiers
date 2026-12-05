import pytest

from verifiers.v1.cli.validate import RESULTS_FILE, SUMMARY_FILE, load_results

ALL_RESULT = b'{"task_key":"a","mode":"all","gold":{},"noop":{}}\n'


@pytest.mark.parametrize(
    ("summary", "results"),
    [
        (b'{"mode":"all"}\n', ALL_RESULT),
        (b'{"mode":"all"}\n', b""),
        (None, ALL_RESULT),
    ],
    ids=["saved run", "empty run", "results without summary"],
)
def test_resume_preserves_results_on_mode_change(tmp_path, summary, results):
    if summary is not None:
        (tmp_path / SUMMARY_FILE).write_bytes(summary)
    path = tmp_path / RESULTS_FILE
    path.write_bytes(results)

    with pytest.raises(
        SystemExit,
        match="cannot change validation mode from 'all' to 'setup' on resume",
    ):
        load_results(tmp_path, ["a"], "setup")

    assert path.read_bytes() == results
