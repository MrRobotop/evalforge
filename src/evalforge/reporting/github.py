"""Thin glue for posting / upserting evalforge PR comments.

Why ``gh`` CLI rather than ``requests``? Two reasons:

1. CI environments (GitHub Actions) already have ``gh`` authenticated
   via ``GITHUB_TOKEN``; we'd duplicate that plumbing if we used the
   REST API directly.
2. ``gh`` already handles pagination / rate limits / auth refresh,
   which we'd otherwise reinvent badly.

The flip side is shelling out: we make the seam testable by accepting
an injected ``runner`` callable, so unit tests don't have to monkey
with subprocess.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable

from evalforge.reporting.pr_comment import PR_COMMENT_MARKER

GhRunner = Callable[[list[str]], "GhResult"]


class GhResult:
    """Minimal stand-in for ``subprocess.CompletedProcess`` with the
    fields we use, so tests can construct one without a real process."""

    __slots__ = ("returncode", "stderr", "stdout")

    def __init__(self, *, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def default_gh_runner(args: list[str]) -> GhResult:
    """Run ``gh`` and capture stdout/stderr. Raises ``FileNotFoundError``
    if ``gh`` is not on PATH; the caller is expected to handle that
    (the post-comment CLI will fall back to printing the comment to
    stdout instead of crashing the whole CI step).
    """
    if shutil.which("gh") is None:
        raise FileNotFoundError(
            "the GitHub CLI ('gh') is required for upserting PR comments; "
            "install it or set EVALFORGE_PR_COMMENT_DRY_RUN=1"
        )
    proc = subprocess.run(  # noqa: S603 -- args are not user-controlled
        args,
        check=False,
        capture_output=True,
        text=True,
    )
    return GhResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


def upsert_pr_comment(
    *,
    repo: str,
    pr_number: int,
    body: str,
    runner: GhRunner | None = None,
) -> str:
    """Post the comment, or update the existing evalforge comment in place.

    Idempotency strategy: list comments, find the one whose body starts
    with ``PR_COMMENT_MARKER``, and if found update it (PATCH); else
    create a new one. CI runs every push -- without upsert the PR
    accumulates a comment per push, which is unreadable.

    Returns the URL (``html_url``) of the comment, or empty string if
    the API didn't return one (older ``gh`` versions).
    """
    run = runner or default_gh_runner
    existing_id = _find_existing_comment_id(repo=repo, pr_number=pr_number, runner=run)

    if existing_id is not None:
        return _patch_comment(repo=repo, comment_id=existing_id, body=body, runner=run)
    return _create_comment(repo=repo, pr_number=pr_number, body=body, runner=run)


def _find_existing_comment_id(*, repo: str, pr_number: int, runner: GhRunner) -> int | None:
    """Return the id of the existing evalforge PR comment, if any.

    PR comments live on the *issue* endpoint (yes, GitHub is weird).
    We page through all of them looking for our marker; ``--paginate``
    handles >100-comment threads transparently.
    """
    args = [
        "gh",
        "api",
        "--paginate",
        "-H",
        "Accept: application/vnd.github+json",
        f"/repos/{repo}/issues/{pr_number}/comments",
    ]
    res = runner(args)
    if res.returncode != 0:
        # Don't fail loudly: if listing fails, fall back to "create new"
        # rather than blocking the whole workflow.
        return None
    try:
        comments = json.loads(res.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(comments, list):
        return None
    for c in comments:
        body = c.get("body") or ""
        if body.startswith(PR_COMMENT_MARKER):
            cid = c.get("id")
            if isinstance(cid, int):
                return cid
    return None


def _create_comment(*, repo: str, pr_number: int, body: str, runner: GhRunner) -> str:
    args = [
        "gh",
        "api",
        "-X",
        "POST",
        "-H",
        "Accept: application/vnd.github+json",
        "-f",
        f"body={body}",
        f"/repos/{repo}/issues/{pr_number}/comments",
    ]
    res = runner(args)
    if res.returncode != 0:
        raise RuntimeError(f"failed to create PR comment (exit={res.returncode}): {res.stderr}")
    return _extract_html_url(res.stdout)


def _patch_comment(*, repo: str, comment_id: int, body: str, runner: GhRunner) -> str:
    args = [
        "gh",
        "api",
        "-X",
        "PATCH",
        "-H",
        "Accept: application/vnd.github+json",
        "-f",
        f"body={body}",
        f"/repos/{repo}/issues/comments/{comment_id}",
    ]
    res = runner(args)
    if res.returncode != 0:
        raise RuntimeError(
            f"failed to update PR comment {comment_id} (exit={res.returncode}): {res.stderr}"
        )
    return _extract_html_url(res.stdout)


def _extract_html_url(stdout: str) -> str:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        return ""
    url = data.get("html_url") if isinstance(data, dict) else None
    return url if isinstance(url, str) else ""
