"""Resuming a paid fal job never submits, and never returns the clip of other inputs."""

from __future__ import annotations

import pytest

from tests.tools.fal_queue_fake import TOOLS, VIDEO, assert_recoverable, fal, run  # noqa: F401
from tools.video.gemini_omni_fal import GeminiOmniFalVideo
from tools.video.kling_video import KlingVideo
from tools.video.seedance_video import SeedanceVideo
from tools.video.veo_video import VeoVideo


@pytest.fixture
def lost_job(fal, tmp_path):
    fal.script["status"] = [(401, {})]
    job = run(SeedanceVideo, tmp_path).data["resume_job"]
    fal.requests.clear()
    return job


@pytest.mark.parametrize(
    ("tool", "extra", "changes", "message"),
    [
        (KlingVideo, {}, {}, "belongs to seedance_video"),
        (SeedanceVideo, {"prompt": "a dog"}, {}, "different prompt"),
        (SeedanceVideo, {"model_variant": "fast"}, {}, "different model_variant"),
        (SeedanceVideo, {}, {"status_url": "https://evil.test/requests/job-1/status"}, "invalid status_url"),
        (SeedanceVideo, {}, {"response_url": "https://queue.fal.run/o/a/requests/job-9"}, "invalid response_url"),
        (SeedanceVideo, {}, {"settings": None}, "incomplete"),
        (SeedanceVideo, {"poll_timeout": 0}, {}, "poll_timeout"),
    ],
)
def test_mismatched_resume_sends_nothing(fal, lost_job, tool, extra, changes, message):
    result = tool().execute({**extra, "resume_job": {**lost_job, **changes}})
    assert not result.success and message in result.error
    assert fal.requests == []


def test_resume_accepts_the_same_inputs_and_a_new_output_path(fal, lost_job, tmp_path):
    result = run(SeedanceVideo, tmp_path, resume_job=lost_job, output_path=str(tmp_path / "other.mp4"))
    assert result.success, result.error
    assert result.data["output"] == str(tmp_path / "other.mp4")
    assert not (tmp_path / "clip.mp4").exists()
    assert fal.count("submit") == 0


def test_veo_resumes_on_fal_when_google_is_configured(fal, tmp_path, monkeypatch):
    fal.script["status"] = [(401, {})]
    inputs = {"model_variant": "veo3.1/fast", "backend": "fal"}
    job = run(VeoVideo, tmp_path, **inputs).data["resume_job"]
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    assert "is a fal job" in VeoVideo().execute({"resume_job": job, "backend": "google"}).error
    result = VeoVideo().execute({"resume_job": job})
    assert result.success, result.error
    assert result.cost_usd == VeoVideo().estimate_cost(inputs)
    assert fal.count("submit") == 1


def test_selector_resumes_with_the_tool_that_submitted(fal, lost_job):
    from tools.video.video_selector import VideoSelector

    result = VideoSelector().execute({"prompt": "a cat", "resume_job": lost_job})
    assert result.success, result.error
    assert result.data["selected_tool"] == "seedance_video"
    assert fal.count("submit") == 0
    unknown = VideoSelector().execute({"resume_job": {**lost_job, "tool": "gone_video"}})
    assert not unknown.success and fal.count("submit") == 0


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("job", [{}, [], "", "job-1", 0, False, {"resume_job": {"tool": "seedance_video"}}], ids=str)
def test_unusable_resume_job_never_submits(fal, tmp_path, tool, job):
    result = run(tool, tmp_path, resume_job=job)
    assert not result.success and "resume_job is not usable" in result.error
    assert fal.requests == []


@pytest.mark.parametrize("job", [{}, [], "", '{"tool": "seedance_video"}', {"provider": "grok"}, {"tool": "runway_video"}], ids=str)
@pytest.mark.parametrize("preferred", [None, "runway_video", "seedance_replicate"])
def test_selector_never_ranks_an_unusable_resume_job(fal, monkeypatch, job, preferred):
    from tools.video.video_selector import VideoSelector

    monkeypatch.setenv("REPLICATE_API_TOKEN", "test")
    monkeypatch.setenv("RUNWAY_API_KEY", "test")
    result = VideoSelector().execute({"prompt": "a cat", "resume_job": job, "preferred_tool": preferred})
    assert not result.success and "resume_job cannot be resumed" in result.error
    assert fal.requests == []


def test_selector_uses_preferred_tool_for_a_job_without_a_tool_name(monkeypatch):
    from tools.base_tool import ToolResult
    from tools.video.grok_video import GrokVideo
    from tools.video.video_selector import VideoSelector

    seen = []
    monkeypatch.setattr(GrokVideo, "execute", lambda self, inputs: seen.append(inputs) or ToolResult(success=True))
    job = {"provider": "grok", "id": "1"}
    assert VideoSelector().execute({"resume_job": job, "preferred_tool": "grok_video"}).success
    assert seen[0]["resume_job"] == job


IMAGE = "https://user.test/a.png"
OTHER = "https://user.test/b.png"


@pytest.mark.parametrize(
    ("tool", "inputs", "changed"),
    [
        (VeoVideo, {}, {"negative_prompt": "rain"}),
        (VeoVideo, {"negative_prompt": "rain"}, {"negative_prompt": "snow"}),
        (VeoVideo, {}, {"auto_fix": False}),
        (VeoVideo, {}, {"safety_tolerance": "6"}),
        (VeoVideo, {"seed": 1}, {"seed": 2}),
        (SeedanceVideo, {"operation": "image_to_video", "image_url": IMAGE}, {"image_url": OTHER}),
        (SeedanceVideo, {"operation": "image_to_video", "image_url": IMAGE}, {"end_image_url": OTHER}),
        (SeedanceVideo, {"operation": "reference_to_video", "reference_image_urls": [IMAGE]}, {"reference_image_urls": [IMAGE, OTHER]}),
        (SeedanceVideo, {"operation": "reference_to_video", "reference_image_urls": [IMAGE]}, {"reference_audio_urls": [OTHER]}),
        (KlingVideo, {"operation": "image_to_video", "image_url": IMAGE}, {"image_url": OTHER}),
        (GeminiOmniFalVideo, {"operation": "edit_video", "video_url": IMAGE}, {"video_url": OTHER}),
    ],
)
def test_changed_inputs_are_refused_by_name(fal, tmp_path, tool, inputs, changed):
    fal.script["status"] = [(401, {})]
    job = run(tool, tmp_path, **inputs).data["resume_job"]
    assert "user.test" not in str(job)
    fal.requests.clear()
    result = run(tool, tmp_path, **{**inputs, **changed}, resume_job=job)
    assert not result.success
    assert "job-1" in result.error and f"different {next(iter(changed))}" in result.error
    assert fal.requests == []
    assert run(tool, tmp_path, **inputs, resume_job=job).success
    assert fal.count("submit") == 0


def test_changed_local_file_is_refused(fal, tmp_path):
    image = tmp_path / "frame.png"
    image.write_bytes(b"one")
    inputs = {"operation": "image_to_video", "image_path": str(image)}
    fal.script["status"] = [(401, {})]
    job = run(VeoVideo, tmp_path, **inputs).data["resume_job"]
    image.write_bytes(b"two")
    result = run(VeoVideo, tmp_path, **inputs, resume_job=job)
    assert not result.success and "different image_path" in result.error
    moved = tmp_path / "moved.png"
    moved.write_bytes(b"one")
    assert run(VeoVideo, tmp_path, **{**inputs, "image_path": str(moved)}, resume_job=job).success
    assert fal.count("submit") == 1


def test_simultaneous_resumes_do_not_share_a_temporary_file(fal, lost_job, tmp_path, monkeypatch):
    from pathlib import Path

    real_replace = Path.replace
    nested = []

    def replace(self, target):
        if not nested:
            nested.append(None)
            nested[0] = SeedanceVideo().execute({"resume_job": lost_job})
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    outer = SeedanceVideo().execute({"resume_job": lost_job})
    assert outer.success and nested[0].success, (outer.error, nested[0].error)
    assert (tmp_path / "clip.mp4").read_bytes() == VIDEO
    assert not list(tmp_path.glob("*.part"))
