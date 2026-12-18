"""Regression checks for the PostHog "cli-error" report.

The reported message -- "Your sign-in is not valid for this app. Run eniloop
login again." -- comes from the Eniloo CLI/auth layer, not from this app.
These tests pin that down so the repository cannot silently grow an
authentication code path (or lose the troubleshooting guidance) without the
claim being re-examined.
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = ["chat.py", "ingest.py"]

# Tokens that would indicate the app itself handles sign-in/sessions. `.env`
# is git-ignored for local overrides only; nothing in the code reads it.
AUTH_MARKERS = [
    "eniloo",
    "login",
    "sign-in",
    "sign_in",
    "signin",
    "oauth",
    "bearer",
    "api_key",
    "apikey",
    "credential",
    "token",
    "session",
    "Authorization",
]


@pytest.mark.parametrize("filename", SOURCE_FILES)
def test_source_has_no_auth_code_path(filename):
    text = (REPO_ROOT / filename).read_text(encoding="utf-8")

    hits = [marker for marker in AUTH_MARKERS if marker.lower() in text.lower()]

    assert hits == [], (
        f"{filename} appears to handle authentication ({hits}), but the app is "
        "documented as fully local. Re-check the PostHog 'cli-error' report "
        "before treating Eniloo sign-in failures as an app bug."
    )


def test_requirements_stay_local_only():
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")

    declared = {
        line.split("==")[0].split(">=")[0].strip().lower()
        for line in requirements.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    assert declared == {"chromadb", "ollama", "pymupdf"}

    for package in declared:
        assert not any(
            marker in package for marker in ("auth", "oauth", "eniloo")
        ), f"unexpected auth-related dependency: {package}"


def test_readme_documents_the_eniloo_sign_in_error():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert "Your sign-in is not valid for this app. Run eniloop login again." in readme
    assert "eniloo login" in readme
