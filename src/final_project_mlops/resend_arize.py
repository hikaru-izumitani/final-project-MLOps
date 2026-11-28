"""Resend records that Arize did not accept (the fallback queue).

    uv run python -m final_project_mlops.resend_arize

Uses the same settings as the API (.env / environment variables).
Exit code 0 if the queue is now empty, 1 otherwise.
"""
from __future__ import annotations

import logging
import sys

from final_project_mlops.adapters.arize_gateway import ArizeGateway
from final_project_mlops.bootstrap import get_monitor


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    monitor = get_monitor()
    if not isinstance(monitor, ArizeGateway):
        print("Arize monitoring is off (ARIZE_ENABLED / ARIZE_API_KEY / ARIZE_SPACE_ID): nothing sent")
        return 1
    result = monitor.resend_queued()
    print(f"sent {result['sent']}, still queued {result['failed']} ({monitor.queue_path})")
    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":      # pragma: no cover
    sys.exit(main())
