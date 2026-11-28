"""Test-wide settings, set before any project module is imported.

- Monitoring is off, so a developer's .env with real Arize keys never makes the
  test suite send data. (load_dotenv does not override variables already set.)
  Tests that need Arize build their own ArizeGateway with a fake client; the one
  live test sets its own variables.
- Celery runs tasks eagerly (in-process, in-memory broker and results), so neither
  Redis nor a worker is needed in tests or CI.
"""
import os

os.environ["ARIZE_ENABLED"] = "false"
os.environ["TASKS_EAGER"] = "true"
