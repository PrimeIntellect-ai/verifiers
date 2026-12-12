"""A resumed validation must not replace results from another check mode."""

import json

import pytest

from verifiers.v1.cli.output import output_path
from verifiers.v1.cli.validate import (
    RESULTS_FILE,
    SUMMARY_FILE,
    check_resume_mode,
    run_validate,
    save_run,
)
from verifiers.v1.configs.cli.validate import ValidateConfig


@pytest.mark.parametrize("mode", ["setup", "gold", "noop"])
async def test_resume_rejects_mode_change_before_writing_results(tmp_path, mode):
    config = ValidateConfig(
        taskset={"id": "scratchpad"},
        runtime={"type": "subprocess"},
        run={"name": "demo", "dir": "demo"},
        output_dir=tmp_path,
    )
    out = output_path(config)
    save_run(config, out, total=1)
    results = out / RESULTS_FILE
    results.write_text(json.dumps({"mode": "all", "reason": "valid"}) + "\n")
    before_results = results.read_bytes()
    before_summary = (out / SUMMARY_FILE).read_bytes()

    resumed = config.model_copy(update={"resume": True, f"only_{mode}": True})
    with pytest.raises(ValueError, match="saved run uses 'all'"):
        await run_validate(resumed)

    assert results.read_bytes() == before_results
    assert (out / SUMMARY_FILE).read_bytes() == before_summary
    check_resume_mode(out, "all")
