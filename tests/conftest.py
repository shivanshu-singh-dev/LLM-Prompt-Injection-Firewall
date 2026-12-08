"""
Pytest configuration isolating test runs from workspace config/ and logs/ directories.
"""

import os
import shutil
import tempfile
from pathlib import Path

_TEST_TMP_DIR = tempfile.mkdtemp(prefix="fw_pytest_runtime_")
os.environ.setdefault("FIREWALL_DB_PATH", str(Path(_TEST_TMP_DIR) / "test_firewall.db"))
os.environ.setdefault("FIREWALL_AUDIT_LOG_FILE", str(Path(_TEST_TMP_DIR) / "test_firewall_audit.jsonl"))
os.environ.setdefault("FIREWALL_KEY_PEPPER", "pytest-ephemeral-pepper-secret-0123456789abcdef")


def pytest_unconfigure(config):
    shutil.rmtree(_TEST_TMP_DIR, ignore_errors=True)
