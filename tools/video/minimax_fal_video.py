"""MiniMax H3 (Hailuo 03) generation through fal.ai."""

from __future__ import annotations

import os
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ResumeSupport,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)
from tools import fal_queue


class MiniMaxFalVideo(BaseTool):
    name = "minimax_fal_video"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "minimax"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API
    dependencies = ["env:FAL_KEY"]
    install_instructions = (
        "Set FAL_KEY (or FAL_AI_API_KEY) from https://fal.ai/dashboard/keys."
    )
    agent_skills = ["minimax-h3", "ai-video-gen"]
    capabilities = ["text_to_video", "image_to_video", "reference_to_video"]
    supports = {
        "text_to_video": True,
        "image_to_video": True,
        "reference_to_video": True,
        "multiple_reference_images": True,
        "reference_video": True,
        "reference_audio": True,
        "native_audio": True,
    }
    best_for = [
        "MiniMax H3 through an existing fal.ai account",
        "2K multimodal reference video",
    ]
    not_good_for = ["offline generation"]
    fallback_tools = ["minimax_video", "runway_video", "comfyui_video"]
    quality_score = 0.95
    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "operation": {
                "type": "string",
                "enum": ["text_to_video", "image_to_video", "reference_to_video"],
                "default": "text_to_video",
            },
            "duration": {"type": "integer", "minimum": 5, "maximum": 15, "default": 5},
            "aspect_ratio": {
                "type": "string",
                "enum": ["adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                "default": "16:9",
            },
            "image_url": {"type": "string"},
            "end_image_url": {"type": "string"},
            "reference_image_urls": {"type": "array", "items": {"type": "string"}},
            "reference_video_urls": {"type": "array", "items": {"type": "string"}},
            "reference_audio_urls": {"type": "array", "items": {"type": "string"}},
            "output_path": {"type": "string"},
            **fal_queue.resume_properties(),
        },
    }
    resume_support = ResumeSupport.FROM_CHECKPOINT
    fal_label = "fal.ai MiniMax H3"
    fal_default_output = "minimax_h3_fal_output.mp4"
    fal_job_fields = (
        "prompt",
        "operation",
        "duration",
        "aspect_ratio",
    )
    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=512, vram_mb=0, disk_mb=500, network_required=True
    )
    retry_policy = RetryPolicy(
        max_retries=2, retryable_errors=["rate_limit", "timeout"]
    )
    idempotency_key_fields = ["prompt", "operation", "duration", "aspect_ratio"]
    side_effects = ["writes video file to output_path", "calls fal.ai API"]
    user_visible_verification = ["Watch the result and verify native audio"]

    @staticmethod
    def _api_key() -> str | None:
        return os.environ.get("FAL_KEY") or os.environ.get("FAL_AI_API_KEY")

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if self._api_key() else ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return round(0.19 * int(inputs.get("duration", 5)), 2)

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 120.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        api_key = self._api_key()
        if not api_key:
            return ToolResult(
                success=False, error="FAL_KEY not set. " + self.install_instructions
            )
        if inputs.get("resume_job") is not None:
            return fal_queue.resume(self, inputs, api_key)

        operation = inputs.get("operation", "text_to_video")
        payload: dict[str, Any] = {
            "prompt": inputs["prompt"],
            "duration": int(inputs.get("duration", 5)),
            "resolution": "2K",
        }
        if operation != "image_to_video":
            payload["aspect_ratio"] = inputs.get("aspect_ratio", "16:9")
        if operation == "image_to_video":
            if not inputs.get("image_url"):
                return ToolResult(
                    success=False, error="image_to_video requires image_url"
                )
            payload["image_url"] = inputs["image_url"]
            if inputs.get("end_image_url"):
                payload["end_image_url"] = inputs["end_image_url"]
        elif operation == "reference_to_video":
            for key in (
                "reference_image_urls",
                "reference_video_urls",
                "reference_audio_urls",
            ):
                if inputs.get(key):
                    payload[key] = inputs[key]
            if not any(
                payload.get(key)
                for key in ("reference_image_urls", "reference_video_urls")
            ):
                return ToolResult(
                    success=False,
                    error="reference_to_video requires a reference image or video",
                )
        endpoint = f"fal-ai/minimax/hailuo-03/{operation.replace('_', '-')}"
        return fal_queue.submit(self, inputs, api_key, endpoint, payload)

    def fal_result_data(
        self, endpoint: str, inputs: dict[str, Any], result: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "provider": "minimax",
            "gateway": "fal.ai",
            "model": endpoint,
            "operation": inputs.get("operation", "text_to_video"),
        }
