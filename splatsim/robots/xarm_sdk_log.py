"""Silencia un solo aviso del SDK del xArm: "The mode may be incorrect, just as a reminder, mode: N (M)".

El SDK (xarm/x3/base.py) lo imprime cada vez que cambia el modo antes de que el controlador informe el
modo nuevo, así que sale siempre aunque el brazo esté bien. Una comprobación de modo para evitarlo hizo
que el robot nunca quedara listo, así que solo se filtra el mensaje; los demás [SDK] siguen saliendo.
"""
import logging

MODE_REMINDER = "The mode may be incorrect, just as a reminder"


class _DropModeReminder(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not str(record.msg).startswith(MODE_REMINDER)


def quiet_mode_reminder() -> None:
    """Agrega el filtro al logger del SDK (una sola vez)."""
    from xarm.core.utils.log import logger
    if not any(isinstance(f, _DropModeReminder) for f in logger.filters):
        logger.addFilter(_DropModeReminder())
