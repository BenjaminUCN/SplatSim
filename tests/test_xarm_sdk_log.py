"""Solo se filtra el aviso de modo del SDK del xArm; los demás mensajes [SDK] siguen."""
import io
import logging

import pytest

pytest.importorskip("xarm")
from xarm.core.utils.log import logger  # noqa: E402

from splatsim.robots.xarm_sdk_log import quiet_mode_reminder  # noqa: E402


def test_only_the_mode_reminder_is_dropped():
    quiet_mode_reminder()
    quiet_mode_reminder()                 # idempotente
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    logger.addHandler(handler)
    try:
        logger.warning("The mode may be incorrect, just as a reminder, mode: {} ({})".format(4, 0))
        logger.warning("ControllerError, code: 31")
    finally:
        logger.removeHandler(handler)
    text = out.getvalue()
    assert "mode may be incorrect" not in text
    assert "ControllerError, code: 31" in text
