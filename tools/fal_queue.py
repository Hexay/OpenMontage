"""Submit, wait for and collect one paid fal queue job for the hand-written video tools.

The submission is sent once and never retried. Status, result and download requests are
retried a few times (see provider_reads). If that is not enough the result carries
``resume_job``, which fetches the same clip later.

A tool that uses this module defines ``fal_label``, ``fal_default_output``,
``fal_job_fields`` and ``fal_result_data``, and adds ``resume_properties()`` to its schema.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from tools.base_tool import ToolResult, _fingerprint_value
from tools.provider_jobs import download, save_job
from tools.provider_reads import ReadError, clean, describe, read, status_code

_QUEUE_HOST = "queue.fal.run"
_POLL_INTERVAL_SECONDS = 5
# Time for fetching a finished clip, counted separately from the wait for the job.
_COLLECT_SECONDS = 300


class _JobFailed(RuntimeError):
    """fal ended the job without a clip."""


def resume_properties(poll_timeout: int = 1800) -> dict[str, Any]:
    return {
        "resume_job": {
            "type": "object",
            "description": (
                "data.resume_job from an earlier fal call of this tool. Fetches that clip "
                "without submitting or paying again; other inputs may be left out."
            ),
        },
        "job_path": {
            "type": "string",
            "description": "Where to save resume_job as JSON right after a fal submission.",
        },
        "poll_timeout": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": poll_timeout,
            "description": "Seconds to wait for a fal job before returning resume_job.",
        },
    }


def submit(tool, inputs: dict[str, Any], api_key: str, endpoint: str, payload: dict[str, Any]) -> ToolResult:
    """Submit one paid job, then wait for the clip."""
    started = time.time()
    request_id = None
    try:
        timeout = _poll_timeout(tool, inputs)
        digests = _digests(tool, inputs)
    except (ValueError, OSError) as exc:
        return ToolResult(success=False, error=str(exc))
    try:
        response = requests.post(
            f"https://{_QUEUE_HOST}/{endpoint}", headers=_headers(api_key), json=payload, timeout=30
        )
        response.raise_for_status()
        queued = response.json()
        request_id = queued.get("request_id")
        job = {
            "tool": tool.name,
            "endpoint": endpoint,
            "request_id": request_id,
            "status_url": queued["status_url"],
            "response_url": queued["response_url"],
            "output_path": str(inputs.get("output_path") or tool.fal_default_output),
            "settings": {key: inputs[key] for key in tool.fal_job_fields if inputs.get(key) is not None},
            "input_digests": digests,
        }
    except Exception as exc:
        status = status_code(exc)
        if status is not None and 400 <= status < 500 and status != 408:
            reason = f"fal rejected the request ({describe(exc)})"
        else:
            accepted = f"fal accepted job {request_id}" if request_id else "fal may have accepted a paid job"
            reason = (
                f"the submission got no usable answer ({describe(exc)}). {accepted}; "
                "check https://fal.ai/dashboard before submitting again"
            )
        return ToolResult(
            success=False,
            error=f"{tool.fal_label} generation failed: {reason}",
            data={"request_id": request_id} if request_id else {},
        )
    return _collect(tool, inputs, api_key, job, timeout, started, resumed=False)


def resume(tool, inputs: dict[str, Any], api_key: str) -> ToolResult:
    """Fetch the clip of an earlier job. Sends no submission, whatever resume_job holds."""
    started = time.time()
    try:
        timeout = _poll_timeout(tool, inputs)
        job = _checked_job(tool, inputs)
    except (ValueError, OSError) as exc:
        return ToolResult(success=False, error=f"{exc}. Nothing was submitted")
    return _collect(tool, inputs, api_key, job, timeout, started, resumed=True)


def _checked_job(tool, inputs: dict[str, Any]) -> dict[str, Any]:
    job = inputs["resume_job"]
    if not isinstance(job, dict) or not job.get("tool"):
        raise ValueError("resume_job is not usable; pass the data.resume_job object back unchanged")
    if job["tool"] != tool.name:
        raise ValueError(f"resume_job belongs to {job['tool']}, not {tool.name}")
    required = ("endpoint", "request_id", "status_url", "response_url", "output_path")
    complete = all(isinstance(job.get(key), str) and job[key] for key in required)
    complete = complete and all(isinstance(job.get(key), dict) for key in ("settings", "input_digests"))
    if not complete or "prompt" not in job["settings"]:
        raise ValueError("resume_job is incomplete; pass the data.resume_job object back unchanged")
    for key in ("status_url", "response_url"):
        url = urlparse(job[key])
        # The API key is sent to these addresses.
        if url.scheme != "https" or url.netloc != _QUEUE_HOST or job["request_id"] not in url.path.split("/"):
            raise ValueError(f"resume_job has an invalid {key}")
    properties = tool.input_schema["properties"]
    for key, digest in _digests(tool, inputs).items():
        default = properties.get(key, {}).get("default")
        if digest != job["input_digests"].get(key, _digest(default)):
            raise ValueError(
                f"fal job {job['request_id']} was submitted with a different {key}. Leave {key} out "
                "to fetch that clip, or leave resume_job out to pay for a new one"
            )
    return job


def _digests(tool, inputs: dict[str, Any]) -> dict[str, str]:
    """Hash each generation input that is set, so a resume can tell which one changed."""
    # video_selector uploads reference_image_path itself and passes on only a fresh image_url.
    keys = {*tool.input_schema["properties"], "reference_image_path"} - {"output_path", *resume_properties()}
    return {key: _digest(inputs[key]) for key in sorted(keys) if inputs.get(key) not in (None, "", [])}


def _digest(value: Any) -> str:
    """Hash a value; a path to a local file counts as the file's content."""
    value = _fingerprint_value(value)
    text = json.dumps(value, sort_keys=True, default=str) if isinstance(value, (dict, list)) else str(value)
    return hashlib.sha256(text.encode()).hexdigest()


def _collect(
    tool, inputs: dict[str, Any], api_key: str, job: dict[str, Any], timeout: float, started: float, *, resumed: bool
) -> ToolResult:
    headers = _headers(api_key)
    settings = job["settings"] if resumed else inputs
    path = Path(inputs.get("output_path") or job["output_path"])
    try:
        if not resumed:
            save_job(inputs.get("job_path"), job)
        _wait(job, headers, timeout, check_now=resumed)
        deadline = time.monotonic() + _COLLECT_SECONDS
        result = _fetch_result(job, headers, deadline)
        video = result.get("video") if isinstance(result, dict) else None
        if not isinstance(video, dict) or not video.get("url"):
            raise ReadError("the finished job returned no video")
        read(lambda: download(video["url"], path), "video download", deadline)
    except _JobFailed as exc:
        return ToolResult(
            success=False,
            error=f"{tool.fal_label} generation failed: fal job {job['request_id']} {exc}",
            data={"request_id": job["request_id"]},
            duration_seconds=round(time.time() - started, 2),
            model=job["endpoint"],
        )
    except Exception as exc:
        return ToolResult(
            success=False,
            error=(
                f"{tool.fal_label} generation was submitted, but the clip was not fetched: {describe(exc)}. "
                f"fal job {job['request_id']} may still finish and be billed. To fetch it without "
                f"paying again, call {tool.name} with resume_job set to data.resume_job of this "
                "result; do not submit the prompt again"
            ),
            data={"request_id": job["request_id"], "resume_job": job},
            duration_seconds=round(time.time() - started, 2),
            model=job["endpoint"],
        )

    from tools.video._shared import probe_output

    return ToolResult(
        success=True,
        data={
            **tool.fal_result_data(job["endpoint"], settings, result),
            "request_id": job["request_id"],
            "output": str(path),
            "output_path": str(path),
            **probe_output(path),
        },
        artifacts=[str(path)],
        cost_usd=tool.estimate_cost(settings),
        duration_seconds=round(time.time() - started, 2),
        model=job["endpoint"],
    )


def _wait(job: dict[str, Any], headers: dict[str, str], timeout: float, *, check_now: bool) -> None:
    deadline = time.monotonic() + timeout
    if not check_now:
        time.sleep(min(_POLL_INTERVAL_SECONDS, timeout))
    while True:
        body = read(lambda: _get_json(job["status_url"], headers, 15), "status", deadline)
        state = str(body.get("status", "")).upper()
        # fal reports a failed job as COMPLETED with an error.
        if state in {"FAILED", "CANCELLED", "CANCELED"} or (state == "COMPLETED" and body.get("error")):
            detail = clean(body.get("error") or body.get("error_type") or "no detail")
            raise _JobFailed(f"{'failed' if state == 'COMPLETED' else state.lower()}: {detail}")
        if state == "COMPLETED":
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ReadError(f"it was still running after {timeout:g} seconds")
        time.sleep(min(_POLL_INTERVAL_SECONDS, remaining))


def _fetch_result(job: dict[str, Any], headers: dict[str, str], deadline: float) -> Any:
    """Here fal documents 400 as not complete yet, 422 as rejected input and 499 as cancelled."""
    try:
        return read(lambda: _get_json(job["response_url"], headers, 30), "result", deadline, not_ready=(400,))
    except ReadError as exc:
        if exc.status in {422, 499}:
            raise _JobFailed(f"failed: {exc}") from None
        raise


def _get_json(url: str, headers: dict[str, str], timeout: int) -> Any:
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Key {api_key}", "Content-Type": "application/json"}


def _poll_timeout(tool, inputs: dict[str, Any]) -> float:
    value = inputs.get("poll_timeout")
    if value is None:
        value = tool.input_schema["properties"]["poll_timeout"]["default"]
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        timeout = 0.0
    if not 0 < timeout < float("inf"):
        raise ValueError("poll_timeout must be a positive number of seconds")
    return timeout
