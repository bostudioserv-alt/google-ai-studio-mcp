#!/usr/bin/env python3
"""Google AI Studio MCP Server (`google-ai-studio-mcp`).

Mirrors `google-flow-mcp`'s dual-engine design:
1. Browser Sign-In Mode (Default — zero API key required):
   Drives `https://aistudio.google.com` using a dedicated persistent Google Chrome profile
   at `~/.google-ai-studio-mcp/chrome-profile`. Call `aistudio_browser_login` once to sign in.
2. Official Gemini API Mode (Optional — pass `use_browser=False`):
   Calls the official `google-genai` SDK directly using `GEMINI_API_KEY`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP  # type: ignore

from aistudio_mcp.api_engine import (
    generate_image_via_api,
    generate_tts_via_api,
    generate_video_via_api,
    get_api_key,
    list_models_via_api,
    run_prompt_via_api,
    transcribe_via_api,
)
from aistudio_mcp.browser_engine import (
    generate_media_via_browser,
    generate_speech_via_browser,
    get_media_dir,
    inspect_aistudio_ui,
    login_and_verify_aistudio_session,
    run_prompt_via_browser,
)

mcp = FastMCP(
    "google-ai-studio",
    instructions=(
        "Google AI Studio MCP Server (`aistudio.google.com`). "
        "Supports BOTH browser sign-in mode (default, using the user's logged-in Google account in a dedicated "
        "Chrome profile at ~/.google-ai-studio-mcp/chrome-profile with zero API key required) AND optional "
        "Gemini API mode (`use_browser=False`, using GEMINI_API_KEY). "
        "If the user has not signed in to the AI Studio browser profile yet, call `aistudio_browser_login` once."
    ),
)

_MAX_INLINE_IMAGE_BYTES = 3 * 1024 * 1024
_JOBS: Dict[str, Dict[str, Any]] = {}
_BROWSER_LOCK = threading.Lock()
_CHECK_WAIT_MAX = 45


def _with_inline_image(result: Dict[str, Any], show_image: bool = False) -> Any:
    path = result.get("output_path")
    if not (show_image and path and os.path.isfile(path)):
        return result
    if os.path.getsize(path) > _MAX_INLINE_IMAGE_BYTES:
        return result
    try:
        from mcp.types import CallToolResult, TextContent

        try:
            from mcp.server.mcpserver import Image
        except ImportError:
            from mcp.server.fastmcp import Image  # type: ignore

        image = Image(path=path).to_image_content()
        content = [TextContent(type="text", text=json.dumps(result, indent=2)), image]
        return CallToolResult(content=content, structured_content={"result": result})
    except Exception:
        return result


def _start_bg_job(kind: str, fn: Any, kwargs: Dict[str, Any], lock_browser: bool = True) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:8]
    _JOBS[job_id] = {"status": "generating", "kind": kind, "started_at": time.time()}

    def run() -> None:
        try:
            if lock_browser:
                with _BROWSER_LOCK:
                    _JOBS[job_id]["status"] = "generating"
                    res = fn(**kwargs)
            else:
                res = fn(**kwargs)
            _JOBS[job_id] = {"status": "done", "kind": kind, "result": res}
        except Exception as e:
            _JOBS[job_id] = {"status": "error", "kind": kind, "result": {"status": "error", "message": str(e)}}

    if lock_browser and _BROWSER_LOCK.locked():
        _JOBS[job_id]["status"] = "queued"
    threading.Thread(target=run, daemon=True, name=f"aistudio-{kind}-{job_id}").start()
    return {
        "status": "generating",
        "job_id": job_id,
        "kind": kind,
        "message": (
            f"Started {kind} generation in Google AI Studio. Call `aistudio_check_job` with "
            f"job_id '{job_id}' to poll status and retrieve the saved file."
        ),
    }


@mcp.tool()
def aistudio_browser_login(wait_seconds: int = 180) -> Dict[str, Any]:
    """Open Google AI Studio (`https://aistudio.google.com`) in a visible Chrome window to sign in once with your Google account.

    Saves your sign-in in `~/.google-ai-studio-mcp/chrome-profile` so all AI Studio tools can run using your account without an API key.

    Args:
        wait_seconds: Seconds to wait for you to finish signing in (default 180).
    """
    with _BROWSER_LOCK:
        return login_and_verify_aistudio_session(wait_seconds=wait_seconds)


@mcp.tool()
def aistudio_prompt(
    prompt: str,
    model: Optional[str] = None,
    system_instruction: Optional[str] = None,
    files: Optional[List[str]] = None,
    google_search: bool = False,
    temperature: Optional[float] = None,
    use_browser: bool = True,
) -> Dict[str, Any]:
    """Run a text or multimodal prompt in Google AI Studio (chat playground or Gemini API).

    Args:
        prompt: The prompt or question to run.
        model: Optional model name (e.g. 'gemini-4-hydrogen', 'gemini-4-neon').
        system_instruction: Optional system instruction.
        files: Optional list of local file paths (images, PDFs, audio, video) to attach.
        google_search: Enable Google Search grounding when True.
        temperature: Optional sampling temperature (API mode).
        use_browser: True (default) uses your signed-in Chrome session at aistudio.google.com; False uses GEMINI_API_KEY.
    """
    if use_browser:
        with _BROWSER_LOCK:
            return run_prompt_via_browser(
                prompt=prompt,
                model=model,
                system_instruction=system_instruction,
                files=files,
                google_search=google_search,
            )
    return run_prompt_via_api(
        prompt=prompt,
        model=model,
        system_instruction=system_instruction,
        files=files,
        google_search=google_search,
        temperature=temperature,
    )


@mcp.tool()
def aistudio_tts(
    text: str,
    voice: str = "Kore",
    style_instructions: Optional[str] = None,
    multi_speaker: Optional[Dict[str, str]] = None,
    model: Optional[str] = None,
    output_path: Optional[str] = None,
    use_browser: bool = True,
) -> Dict[str, Any]:
    """Generate Arabic or English studio voiceover / speech (single-speaker or multi-speaker dialogue) in Google AI Studio.

    Saves a ready-to-use WAV/audio file into `~/Downloads/google-ai-studio` (or `output_path`).

    Args:
        text: The script or multi-speaker dialogue to speak (e.g. "Host: Welcome!\\nGuest: Thanks!").
        voice: Voice name (e.g. 'Kore', 'Puck', 'Charon', 'Zephyr', 'Aoede', 'Fenrir'). Default 'Kore'.
        style_instructions: Optional tone/pacing/accent direction (e.g. 'Warm Egyptian Arabic narrator, confident commercial pace').
        multi_speaker: Optional dict mapping speaker names to voice names (e.g. {"Host": "Kore", "Guest": "Puck"}).
        model: Optional TTS model name (API mode default: 'gemini-3.8-flash-tts').
        output_path: Optional local file path for the saved WAV.
        use_browser: True (default) drives aistudio.google.com/generate-speech in Chrome; False uses Gemini TTS API.
    """
    if use_browser:
        with _BROWSER_LOCK:
            return generate_speech_via_browser(
                text=text,
                voice=voice,
                style_instructions=style_instructions,
                multi_speaker=multi_speaker,
                output_path=output_path,
            )
    return generate_tts_via_api(
        text=text,
        voice=voice,
        style_instructions=style_instructions,
        multi_speaker=multi_speaker,
        model=model,
        output_path=output_path,
    )


@mcp.tool()
def aistudio_generate_image(
    prompt: str,
    aspect_ratio: str = "1:1",
    reference_images: Optional[List[str]] = None,
    model: Optional[str] = None,
    output_path: Optional[str] = None,
    use_browser: bool = True,
) -> Any:
    """Generate or edit a high-resolution image in Google AI Studio (Nano Banana / Imagen).

    Args:
        prompt: Detailed visual art-direction prompt.
        aspect_ratio: '1:1', '16:9', '9:16', '4:3', '3:4', or '4:5'. Default '1:1'.
        reference_images: Optional local image paths for editing or style/subject reference.
        model: Optional model name (API mode default: 'gemini-nano-banana-2.1').
        output_path: Optional local file path to save the image.
        use_browser: True (default) uses your AI Studio Chrome session; False uses Gemini API.
    """
    if use_browser:
        with _BROWSER_LOCK:
            res = generate_media_via_browser(
                prompt=prompt,
                media_kind="image",
                aspect_ratio=aspect_ratio,
                reference_files=reference_images,
                output_path=output_path,
                wait_timeout=240,
            )
    else:
        res = generate_image_via_api(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            reference_images=reference_images,
            model=model,
            output_path=output_path,
        )
    return _with_inline_image(res, show_image=True)


@mcp.tool()
def aistudio_generate_video(
    prompt: str,
    aspect_ratio: str = "16:9",
    first_frame: Optional[str] = None,
    duration: int = 8,
    model: Optional[str] = None,
    output_path: Optional[str] = None,
    use_browser: bool = True,
) -> Dict[str, Any]:
    """Start a video generation job in Google AI Studio (Veo / Gemini Omni).

    Returns a `job_id` immediately because video clips take 1-5 minutes; poll with `aistudio_check_job`.

    Args:
        prompt: Scene, motion, camera, lighting, and audio prompt.
        aspect_ratio: '16:9' or '9:16'. Default '16:9'.
        first_frame: Optional local starting frame image path.
        duration: Video duration in seconds (default 8).
        model: Optional model name (API mode default: 'gemini-omni-1.2-flash').
        output_path: Optional local MP4 output path.
        use_browser: True (default) drives AI Studio Video in Chrome; False uses Gemini API.
    """
    if use_browser:
        return _start_bg_job(
            "video",
            generate_media_via_browser,
            dict(
                prompt=prompt,
                media_kind="video",
                aspect_ratio=aspect_ratio,
                reference_files=[first_frame] if first_frame else None,
                output_path=output_path,
                wait_timeout=480,
            ),
            lock_browser=True,
        )
    return _start_bg_job(
        "video",
        generate_video_via_api,
        dict(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            first_frame=first_frame,
            duration=duration,
            model=model,
            output_path=output_path,
        ),
        lock_browser=False,
    )


@mcp.tool()
def aistudio_generate_music(
    prompt: str,
    output_path: Optional[str] = None,
    use_browser: bool = True,
) -> Dict[str, Any]:
    """Generate a music track in Google AI Studio (Lyria / Media Studio).

    Args:
        prompt: Genre, mood, BPM, instruments, and structure description.
        output_path: Optional output audio file path.
        use_browser: True (default) uses AI Studio Media in Chrome.
    """
    return _start_bg_job(
        "music",
        generate_media_via_browser,
        dict(
            prompt=prompt,
            media_kind="music",
            aspect_ratio="",
            output_path=output_path,
            wait_timeout=240,
        ),
        lock_browser=True,
    )


@mcp.tool()
def aistudio_analyze_media(
    question: str,
    files: Optional[List[str]] = None,
    youtube_url: Optional[str] = None,
    model: Optional[str] = None,
    system_instruction: Optional[str] = None,
    use_browser: bool = True,
) -> Dict[str, Any]:
    """Analyze local videos, audio recordings, PDFs, images, or a YouTube URL using Google AI Studio.

    Args:
        question: What to analyze, extract, or summarize.
        files: Optional list of local file paths (video, audio, PDF, images).
        youtube_url: Optional YouTube video URL to analyze.
        model: Optional model name.
        system_instruction: Optional system instruction.
        use_browser: True (default) uses your AI Studio Chrome session; False uses Gemini API.
    """
    full_q = f"{question}\n\nYouTube URL: {youtube_url}" if (youtube_url and use_browser) else question
    if use_browser:
        with _BROWSER_LOCK:
            return run_prompt_via_browser(
                prompt=full_q,
                model=model,
                system_instruction=system_instruction,
                files=files,
            )
    return run_prompt_via_api(
        prompt=question,
        model=model,
        system_instruction=system_instruction,
        files=files,
        youtube_url=youtube_url,
    )


@mcp.tool()
def aistudio_transcribe(
    file_path: str,
    format: str = "srt",
    include_speakers: bool = True,
    include_timestamps: bool = True,
    language: Optional[str] = None,
    output_path: Optional[str] = None,
    use_browser: bool = True,
) -> Dict[str, Any]:
    """Transcribe a local audio or video file with timestamps and speaker labels (.srt, .md, .txt, .json).

    Args:
        file_path: Local path to the audio or video file.
        format: Output format: 'srt', 'md', 'txt', or 'json'. Default 'srt'.
        include_speakers: Include speaker diarization labels (default True).
        include_timestamps: Include timestamps (default True).
        language: Optional spoken language hint (e.g. 'Arabic', 'Egyptian Arabic', 'English').
        output_path: Optional output transcript path.
        use_browser: True (default) runs via AI Studio Chrome; False uses Gemini API directly.
    """
    if use_browser:
        fmt = format.lower().strip()
        prompt = (
            f"Transcribe the attached media in clean {fmt.upper()} format. "
            f"{'Include speaker labels. ' if include_speakers else ''}"
            f"{'Include accurate timestamps. ' if include_timestamps else ''}"
            f"{f'Language: {language}. ' if language else ''}"
            "Return ONLY the transcript content."
        )
        with _BROWSER_LOCK:
            res = run_prompt_via_browser(prompt=prompt, files=[file_path], wait_timeout=240)
        if res.get("status") == "success" and res.get("text"):
            base = os.path.splitext(os.path.basename(file_path))[0]
            out = output_path or os.path.join(get_media_dir(), f"{base}_transcript.{fmt}")
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                f.write(res["text"])
            res["output_path"] = out
            res["format"] = fmt
        return res
    return transcribe_via_api(
        file_path=file_path,
        format=format,
        include_speakers=include_speakers,
        include_timestamps=include_timestamps,
        language=language,
        output_path=output_path,
    )


@mcp.tool()
def aistudio_check_job(job_id: Optional[str] = None, wait_seconds: int = 45) -> Any:
    """Check progress of an async video/music generation job and return the finished file path when ready.

    Args:
        job_id: The job_id returned by `aistudio_generate_video` or `aistudio_generate_music`.
        wait_seconds: Seconds to wait for completion before returning current status (max 45s).
    """
    if not job_id and _JOBS:
        job_id = list(_JOBS)[-1]
    job = _JOBS.get(job_id or "")
    if job is None:
        return aistudio_show_latest("any")
    deadline = time.time() + max(0, min(wait_seconds, _CHECK_WAIT_MAX))
    while job["status"] in ("generating", "queued") and time.time() < deadline:
        time.sleep(2)
        job = _JOBS[job_id]
    if job["status"] in ("generating", "queued"):
        elapsed = int(time.time() - job.get("started_at", time.time()))
        return {
            "status": job["status"],
            "job_id": job_id,
            "kind": job.get("kind"),
            "elapsed_seconds": elapsed,
            "message": f"Still {job['status']} after {elapsed}s. Call `aistudio_check_job` again with job_id '{job_id}'.",
        }
    return job["result"]


@mcp.tool()
def aistudio_show_latest(media_type: str = "any") -> Any:
    """Show the most recently saved image, audio, video, or transcript in `~/Downloads/google-ai-studio`.

    Args:
        media_type: 'any', 'image', 'audio', 'video', or 'transcript'. Default 'any'.
    """
    ext_map = {
        "image": (".png", ".jpg", ".jpeg", ".webp"),
        "audio": (".wav", ".mp3", ".ogg", ".m4a"),
        "video": (".mp4", ".mov", ".webm"),
        "transcript": (".srt", ".md", ".txt", ".json"),
    }
    allowed = ext_map.get(media_type.lower()) or sum(ext_map.values(), ())
    media_dir = get_media_dir()
    files = [
        p
        for p in glob.glob(os.path.join(media_dir, "*"))
        if os.path.isfile(p) and os.path.splitext(p)[1].lower() in allowed
    ]
    if not files:
        return {"status": "empty", "media_dir": media_dir, "message": f"No saved {media_type} files found yet."}
    latest = max(files, key=os.path.getmtime)
    res = {
        "status": "ok",
        "output_path": latest,
        "size_bytes": os.path.getsize(latest),
        "media_dir": media_dir,
    }
    is_img = os.path.splitext(latest)[1].lower() in ext_map["image"]
    return _with_inline_image(res, show_image=is_img)


@mcp.tool()
def aistudio_list_models(filter_text: Optional[str] = None) -> Dict[str, Any]:
    """List available Gemini / Imagen / Veo / TTS models via the official Gemini API (requires GEMINI_API_KEY).

    Args:
        filter_text: Optional substring filter (e.g. 'tts', 'image', 'flash', 'pro').
    """
    if not get_api_key():
        return {
            "status": "api_key_missing",
            "message": "Set GEMINI_API_KEY to query the live model catalog, or use `aistudio_inspect_ui` in browser mode.",
        }
    return list_models_via_api(filter_text=filter_text)


@mcp.tool()
def aistudio_inspect_ui(route: str = "/prompts/new_chat", show_browser: bool = False) -> Dict[str, Any]:
    """Diagnostic tool: captures a screenshot and lists visible inputs/buttons on a Google AI Studio page.

    Useful if Google updates the AI Studio web UI and you want to verify login state or selectors.

    Args:
        route: AI Studio path (e.g. '/prompts/new_chat', '/generate-speech', '/generate-media').
        show_browser: Show Chrome window visibly while inspecting (default False).
    """
    with _BROWSER_LOCK:
        return inspect_aistudio_ui(route=route, show_browser=show_browser)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Google AI Studio MCP Server (stdio or streamable-http).")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument("--host", default=os.environ.get("AISTUDIO_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AISTUDIO_PORT", "8010")))
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
