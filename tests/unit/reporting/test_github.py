"""Tests for the GitHub PR-comment upsert glue.

We never invoke the real ``gh`` CLI in unit tests -- instead we
inject a fake ``GhRunner`` so we can assert on the exact argv and
script the API responses. This keeps the tests fast, hermetic, and
free of network / auth dependencies.
"""

from __future__ import annotations

import json

import pytest

from evalforge.reporting.github import GhResult, upsert_pr_comment
from evalforge.reporting.pr_comment import PR_COMMENT_MARKER


def _make_runner(responses: list[GhResult]) -> tuple[list[list[str]], object]:
    """Return (recorded_calls, runner). The runner pops responses
    from the front of the list so tests can pre-script the sequence."""
    calls: list[list[str]] = []
    queue = list(responses)

    def runner(args: list[str]) -> GhResult:
        calls.append(args)
        if not queue:
            raise AssertionError(
                f"no scripted response for gh call: {args!r}; "
                f"add another GhResult to the responses list"
            )
        return queue.pop(0)

    return calls, runner


@pytest.mark.fast
def test_upsert_creates_when_no_existing_comment() -> None:
    list_response = GhResult(returncode=0, stdout=json.dumps([]))
    create_response = GhResult(
        returncode=0,
        stdout=json.dumps(
            {"id": 999, "html_url": "https://github.com/x/y/pull/1#issuecomment-999"}
        ),
    )
    calls, runner = _make_runner([list_response, create_response])

    url = upsert_pr_comment(
        repo="x/y", pr_number=1, body=f"{PR_COMMENT_MARKER}\nhello", runner=runner
    )

    assert url == "https://github.com/x/y/pull/1#issuecomment-999"
    # Two calls: list, then POST.
    assert len(calls) == 2
    assert "/repos/x/y/issues/1/comments" in calls[0][-1]
    assert "POST" in calls[1]
    # The body argument carries the marker (idempotency hook).
    body_arg = next(a for a in calls[1] if a.startswith("body="))
    assert PR_COMMENT_MARKER in body_arg


@pytest.mark.fast
def test_upsert_updates_existing_comment_in_place() -> None:
    """When a prior comment already starts with the marker, we PATCH
    that one rather than appending a new comment. Without this the PR
    accumulates one comment per push and becomes unreadable."""
    existing = {
        "id": 42,
        "body": f"{PR_COMMENT_MARKER}\nold body",
    }
    other = {"id": 7, "body": "totally unrelated"}
    list_response = GhResult(returncode=0, stdout=json.dumps([other, existing]))
    patch_response = GhResult(
        returncode=0,
        stdout=json.dumps({"id": 42, "html_url": "https://github.com/x/y/pull/1#issuecomment-42"}),
    )
    calls, runner = _make_runner([list_response, patch_response])

    url = upsert_pr_comment(
        repo="x/y", pr_number=1, body=f"{PR_COMMENT_MARKER}\nnew body", runner=runner
    )

    assert url.endswith("#issuecomment-42")
    # PATCH against the existing comment id, not POST against the issue.
    assert "PATCH" in calls[1]
    assert "/repos/x/y/issues/comments/42" in calls[1][-1]


@pytest.mark.fast
def test_upsert_falls_back_to_create_when_listing_fails() -> None:
    """If the list call fails (rate limit, perms hiccup), we'd rather
    post a fresh comment than break the CI run entirely. The user
    sees a duplicate; better than no signal at all."""
    list_response = GhResult(returncode=1, stderr="rate limited")
    create_response = GhResult(returncode=0, stdout=json.dumps({"id": 1, "html_url": "url"}))
    calls, runner = _make_runner([list_response, create_response])

    url = upsert_pr_comment(repo="x/y", pr_number=1, body=f"{PR_COMMENT_MARKER}\nx", runner=runner)
    assert url == "url"
    assert "POST" in calls[1]


@pytest.mark.fast
def test_upsert_raises_on_create_failure() -> None:
    """A failed POST is *not* something we paper over -- if we can't
    even create the comment, the CI step should fail loudly so the
    error gets fixed."""
    list_response = GhResult(returncode=0, stdout=json.dumps([]))
    create_response = GhResult(returncode=1, stderr="bad creds")
    _, runner = _make_runner([list_response, create_response])

    with pytest.raises(RuntimeError) as exc:
        upsert_pr_comment(repo="x/y", pr_number=1, body=f"{PR_COMMENT_MARKER}\nx", runner=runner)
    assert "bad creds" in str(exc.value)


@pytest.mark.fast
def test_upsert_raises_on_patch_failure() -> None:
    existing = {"id": 42, "body": f"{PR_COMMENT_MARKER}\nold"}
    list_response = GhResult(returncode=0, stdout=json.dumps([existing]))
    patch_response = GhResult(returncode=1, stderr="forbidden")
    _, runner = _make_runner([list_response, patch_response])

    with pytest.raises(RuntimeError) as exc:
        upsert_pr_comment(repo="x/y", pr_number=1, body=f"{PR_COMMENT_MARKER}\nnew", runner=runner)
    assert "forbidden" in str(exc.value)


@pytest.mark.fast
def test_upsert_handles_garbled_list_response() -> None:
    """If the list response is non-JSON (network proxy injecting HTML
    error page), don't crash -- treat it as 'no existing comment'."""
    list_response = GhResult(returncode=0, stdout="<html>500 server error</html>")
    create_response = GhResult(returncode=0, stdout=json.dumps({"id": 1, "html_url": "u"}))
    _, runner = _make_runner([list_response, create_response])
    url = upsert_pr_comment(repo="x/y", pr_number=1, body=f"{PR_COMMENT_MARKER}\nx", runner=runner)
    assert url == "u"


@pytest.mark.fast
def test_upsert_returns_empty_url_when_response_lacks_html_url() -> None:
    """Older `gh` versions sometimes omit ``html_url``; we don't fail
    on that -- the comment was posted, we just can't link to it."""
    list_response = GhResult(returncode=0, stdout=json.dumps([]))
    create_response = GhResult(returncode=0, stdout=json.dumps({"id": 1}))
    _, runner = _make_runner([list_response, create_response])
    url = upsert_pr_comment(repo="x/y", pr_number=1, body=f"{PR_COMMENT_MARKER}\nx", runner=runner)
    assert url == ""
