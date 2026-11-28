"""Test-wide settings.

Monitoring is switched off before any project module is imported, so a developer's
.env with real Arize keys never makes the test suite send data. (load_dotenv does
not override variables that are already set.) Tests that need Arize build their own
ArizeGateway with a fake client; the one live test sets its own variables.
"""
import os

os.environ["ARIZE_ENABLED"] = "false"
