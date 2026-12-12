"""The scope that state shared by a run's processes is keyed by."""

import os
import uuid

from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

_process_scope: str | None = None


def run_scope() -> str:
    """Use a nonempty inherited VF_RUN_ID or mint one scope per process."""
    global _process_scope
    run_id = os.environ.get("VF_RUN_ID")
    if run_id:
        return run_id
    if _process_scope is None:
        _process_scope = uuid.uuid4().hex
        logger.warning(
            "VF_RUN_ID is unset - run-scoped state such as creation limiters covers only "
            "this process (scope %s)",
            _process_scope,
        )
    return _process_scope
