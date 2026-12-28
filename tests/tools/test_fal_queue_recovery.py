"""A paid fal clip must survive failed status, result and download requests."""

from __future__ import annotations

import json
import time
from email.utils import formatdate

import pytest

from tests.tools.fal_queue_fake import TOOLS, VIDEO, assert_recoverable, fal, run  # noqa: F401
from tools.video.seedance_video import SeedanceVideo


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("kind", ["status", "result", "download"])
@pytest.mark.parametrize("fault", [(502, b"bad gateway"), (429, {}), "drop"], ids=["502", "429", "dropped"])
def test_one_failed_read_does_not_lose_the_clip(fal, tmp_path, tool, kind, fault):
    fal.script[kind] = [fault]
    result = run(tool, tmp_path)
    assert result.success, result.error
    assert (tmp_path / "clip.mp4").read_bytes() == VIDEO
    assert fal.count("submit") == 1
    assert fal.count(kind) == 2


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("kind", ["status", "result", "download"])
def test_lasting_outage_returns_a_job_that_resumes_without_paying(fal, tmp_path, tool, kind):
    fal.script[kind] = [(502, b"bad gateway")] * 6
    failed = run(tool, tmp_path)
    assert_recoverable(failed, tool)
    assert fal.count(kind) == 6
    assert not (tmp_path / "clip.mp4").exists()

    job = json.loads(json.dumps(failed.data["resume_job"]))
    resumed = tool().execute({"resume_job": job})
    assert resumed.success, resumed.error
    assert (tmp_path / "clip.mp4").read_bytes() == VIDEO
    assert fal.count("submit") == 1

    fresh = run(tool, tmp_path)
    for result in (fresh, resumed):
        result.data.pop("request_id")
    assert resumed.data == fresh.data
    assert (resumed.model, resumed.cost_usd) == (fresh.model, fresh.cost_usd)


@pytest.mark.parametrize("tool", TOOLS)
def test_run_without_errors_sends_each_request_once(fal, tmp_path, tool):
    result = run(tool, tmp_path)
    assert result.success, result.error
    assert [kind for kind, _ in fal.requests] == ["submit", "status", "result", "download"]
    assert fal.sleeps == [5]


@pytest.mark.parametrize("kind", ["status", "result", "download"])
@pytest.mark.parametrize("status", [401, 403, 404])
def test_permanent_errors_stop_at_once_but_keep_the_job(fal, tmp_path, kind, status):
    fal.script[kind] = [(status, {"detail": "no access"})]
    result = run(SeedanceVideo, tmp_path)
    assert_recoverable(result, SeedanceVideo)
    assert f"HTTP {status}" in result.error
    assert fal.count(kind) == 1


@pytest.mark.parametrize(
    "script",
    [
        {"status": [(200, {"status": "FAILED", "error": "blocked"})]},
        {"status": [(200, {"status": "COMPLETED", "error": "blocked", "error_type": "x"})]},
        {"result": [(499, {"detail": "blocked"})]},
        {"result": [(422, {"detail": [{"msg": "blocked", "input": "https://user.test/?sig=1"}]})]},
    ],
)
def test_failed_job_is_final(fal, tmp_path, script):
    fal.script.update(script)
    result = run(SeedanceVideo, tmp_path)
    assert not result.success
    assert "blocked" in result.error and "user.test" not in result.error
    assert result.data == {"request_id": "job-1"}
    assert fal.count("download") == 0


@pytest.mark.parametrize("fault", [(502, b""), "drop", (200, b"not json")])
def test_submission_is_never_repeated(fal, tmp_path, fault):
    fal.script["submit"] = [fault]
    result = run(SeedanceVideo, tmp_path)
    assert not result.success and "check https://fal.ai/dashboard" in result.error
    assert [kind for kind, _ in fal.requests] == ["submit"]


def test_rejected_submission_gives_the_reason(fal, tmp_path):
    fal.script["submit"] = [(403, {"detail": "Exhausted balance"})]
    result = run(SeedanceVideo, tmp_path)
    assert "rejected" in result.error and "Exhausted balance" in result.error
    assert "dashboard" not in result.error and fal.count("submit") == 1


@pytest.mark.parametrize("as_date", [False, True])
def test_retry_after_is_respected(fal, tmp_path, as_date):
    value = formatdate(time.time() + 41, usegmt=True) if as_date else "40"
    fal.script["status"] = [(429, {}, {"Retry-After": value})]
    assert run(SeedanceVideo, tmp_path).success
    assert 30 < fal.sleeps[1] <= 41


def test_retry_after_beyond_the_time_limit_returns_the_job(fal, tmp_path):
    fal.script["status"] = [(429, {}, {"Retry-After": "7200"})]
    assert_recoverable(run(SeedanceVideo, tmp_path), SeedanceVideo)
    assert fal.sleeps == [5]


def test_slow_job_stops_at_the_time_limit_and_resumes(fal, tmp_path):
    fal.script["status"] = [(200, {"status": "IN_PROGRESS"})] * 1000
    result = run(SeedanceVideo, tmp_path, poll_timeout=60)
    assert_recoverable(result, SeedanceVideo)
    assert "still running after 60 seconds" in result.error
    assert sum(fal.sleeps) == 60


def test_truncated_download_leaves_the_old_file_alone(fal, tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"earlier clip")
    fal.script["download"] = [(200, VIDEO[:50], {"Content-Length": str(len(VIDEO))})] * 6
    assert_recoverable(run(SeedanceVideo, tmp_path), SeedanceVideo)
    assert clip.read_bytes() == b"earlier clip"
    assert list(tmp_path.iterdir()) == [clip]


def test_job_path_is_written_before_waiting(fal, tmp_path):
    fal.script["status"] = [(401, {})]
    result = run(SeedanceVideo, tmp_path, job_path=str(tmp_path / "job.json"))
    assert json.loads((tmp_path / "job.json").read_text()) == result.data["resume_job"]


def test_result_that_is_not_ready_is_waited_for(fal, tmp_path):
    fal.script["result"] = [(400, {"detail": "Request is still in progress"})] * 2
    assert run(SeedanceVideo, tmp_path).success
    assert fal.count("submit") == 1 and fal.count("result") == 3


@pytest.mark.parametrize("tool", TOOLS)
def test_result_that_stays_not_ready_keeps_the_job(fal, tmp_path, tool):
    fal.script["result"] = [(400, {"detail": "Request is still in progress"})] * 6
    failed = run(tool, tmp_path)
    assert_recoverable(failed, tool)
    assert tool().execute({"resume_job": failed.data["resume_job"]}).success
    assert fal.count("submit") == 1


@pytest.mark.parametrize(
    "headers",
    [{"Content-Length": "1200, 1200"}, {"Content-Length": "many"}, {"Content-Length": "\u00b2"},
     {"Content-Length": "9999", "Transfer-Encoding": "chunked"}, {}],
    ids=str,
)
def test_download_ignores_an_unusable_length(monkeypatch, tmp_path, headers):
    from types import SimpleNamespace

    import requests

    from tools.provider_jobs import download

    response = SimpleNamespace(content=VIDEO, headers=headers, raise_for_status=lambda: None)
    monkeypatch.setattr(requests, "get", lambda url, timeout: response)
    assert download("https://media.test/a.mp4", tmp_path / "a.mp4")


def test_accepted_job_without_addresses_is_named(fal, tmp_path):
    fal.script["submit"] = [(200, {"request_id": "job-1"})]
    result = run(SeedanceVideo, tmp_path)
    assert "accepted job job-1" in result.error and result.data == {"request_id": "job-1"}
