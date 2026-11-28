"""Official Gemini / Google AI Studio API Engine (`google-genai` SDK).

Optional fast engine used when `use_browser=False` (or for live model listing / SRT transcription).
Reads `GEMINI_API_KEY` from environment variables.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import re
import struct
import time
import uuid
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import errors, types

from aistudio_mcp.browser_engine import get_media_dir

DEFAULT_CHAT_MODEL = "gemini-4-hydrogen"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
DEFAULT_IMAGE_MODEL = "gemini-nano-banana-2.1"
DEFAULT_VIDEO_MODEL = "gemini-omni-1.2-flash"
DEFAULT_MUSIC_MODEL = "lyria-3.5"
DEFAULT_TRANSCRIBE_MODEL = "gemini-3.5-transcribe"


def get_api_key() -> Optional[str]:
    key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key or key.lower() in {"your_gemini_api_key", "your_gemini_api_key_here", "none"}:
        return None
    return key


def sanitize_error(err: Any) -> str:
    if not err:
        return ""
    if isinstance(err, errors.APIError):
        msg = getattr(err, "message", None) or str(err)
        code = getattr(err, "code", None)
        err_str = f"{code}: {msg}" if code else str(msg)
    else:
        err_str = str(err)
    key = get_api_key()
    if key and len(key) >= 8:
        err_str = err_str.replace(key, "[REDACTED_KEY]")
    err_str = re.sub(r"AIza[0-9A-Za-z_\-]{25,}", "[REDACTED_KEY]", err_str)
    err_str = re.sub(r"Bearer\s+[A-Za-z0-9_\-\.]+", "Bearer [REDACTED]", err_str, flags=re.I)
    return re.sub(r"\s+", " ", err_str).strip()[:500]


def _client() -> genai.Client:
    key = get_api_key()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Either set GEMINI_API_KEY or run with use_browser=True."
        )
    return genai.Client(api_key=key)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:45] or "aistudio_asset"


def _detect_mime(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    table = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
        ".pdf": "application/pdf",
        ".txt": "text/plain",
        ".csv": "text/csv",
    }
    return table.get(ext) or mimetypes.guess_type(file_path)[0] or "application/octet-stream"


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1, bits: int = 16) -> bytes:
    """Wrap raw PCM audio bytes in a standard RIFF WAVE header if not already WAV."""
    if pcm_bytes[:4] == b"RIFF":
        return pcm_bytes
    byte_rate = sample_rate * channels * (bits // 8)
    block_align = channels * (bits // 8)
    data_size = len(pcm_bytes)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits,
        b"data",
        data_size,
    )
    return header + pcm_bytes


def _prepare_file_parts(client: genai.Client, files: List[str]) -> List[Any]:
    parts: List[Any] = []
    for f in files:
        if not f or not os.path.isfile(f):
            raise FileNotFoundError(f"File not found: {f}")
        size = os.path.getsize(f)
        mime = _detect_mime(f)
        if size <= 14 * 1024 * 1024:
            with open(f, "rb") as fp:
                parts.append(types.Part.from_bytes(data=fp.read(), mime_type=mime))
        else:
            uploaded = client.files.upload(file=f)
            deadline = time.time() + 180
            while getattr(uploaded, "state", None) and str(uploaded.state).endswith("PROCESSING"):
                if time.time() > deadline:
                    raise TimeoutError(f"Timed out waiting for uploaded file {f}")
                time.sleep(2)
                uploaded = client.files.get(name=uploaded.name)
            parts.append(uploaded)
    return parts


def run_prompt_via_api(
    prompt: str,
    model: Optional[str] = None,
    system_instruction: Optional[str] = None,
    files: Optional[List[str]] = None,
    youtube_url: Optional[str] = None,
    google_search: bool = False,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    try:
        client = _client()
        contents: List[Any] = []
        if files:
            contents.extend(_prepare_file_parts(client, files))
        if youtube_url:
            contents.append(types.Part.from_uri(file_uri=youtube_url, mime_type="video/*"))
        contents.append(prompt)

        cfg_kwargs: Dict[str, Any] = {}
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if temperature is not None:
            cfg_kwargs["temperature"] = temperature
        if google_search:
            cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

        used_model = model or DEFAULT_CHAT_MODEL
        resp = client.models.generate_content(
            model=used_model,
            contents=contents,
            config=types.GenerateContentConfig(**cfg_kwargs) if cfg_kwargs else None,
        )
        return {
            "status": "success",
            "engine": "api",
            "model": used_model,
            "text": resp.text or "",
        }
    except Exception as e:
        return {"status": "error", "engine": "api", "message": sanitize_error(e)}


def generate_tts_via_api(
    text: str,
    voice: str = "Kore",
    style_instructions: Optional[str] = None,
    multi_speaker: Optional[Dict[str, str]] = None,
    model: Optional[str] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        client = _client()
        used_model = model or DEFAULT_TTS_MODEL
        full_prompt = f"{style_instructions.strip()}\n\n{text}" if style_instructions else text

        if multi_speaker:
            speaker_configs = [
                types.SpeakerVoiceConfig(
                    speaker=spk,
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=v_name)
                    ),
                )
                for spk, v_name in multi_speaker.items()
            ]
            speech_cfg = types.SpeechConfig(
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=speaker_configs
                )
            )
        else:
            speech_cfg = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            )

        resp = client.models.generate_content(
            model=used_model,
            contents=full_prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=speech_cfg,
            ),
        )

        audio_bytes: Optional[bytes] = None
        mime_type = "audio/wav"
        for cand in getattr(resp, "candidates", []) or []:
            for part in getattr(getattr(cand, "content", None), "parts", []) or []:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw = inline.data
                    audio_bytes = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
                    mime_type = getattr(inline, "mime_type", mime_type) or mime_type
                    break
            if audio_bytes:
                break

        if not audio_bytes:
            return {"status": "error", "engine": "api", "message": "Model returned no audio bytes."}

        if "pcm" in mime_type.lower() or "L16" in mime_type or audio_bytes[:4] != b"RIFF":
            m_rate = re.search(r"rate=(\d+)", mime_type)
            rate = int(m_rate.group(1)) if m_rate else 24000
            audio_bytes = _pcm_to_wav(audio_bytes, sample_rate=rate)

        out = output_path or os.path.join(
            get_media_dir(), f"speech_{_slugify(text)}_{uuid.uuid4().hex[:6]}.wav"
        )
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "wb") as f:
            f.write(audio_bytes)

        return {
            "status": "success",
            "engine": "api",
            "model": used_model,
            "voice": multi_speaker or voice,
            "output_path": out,
            "size_bytes": len(audio_bytes),
        }
    except Exception as e:
        return {"status": "error", "engine": "api", "message": sanitize_error(e)}


def generate_image_via_api(
    prompt: str,
    aspect_ratio: str = "1:1",
    reference_images: Optional[List[str]] = None,
    model: Optional[str] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        client = _client()
        used_model = model or DEFAULT_IMAGE_MODEL
        contents: List[Any] = []
        if reference_images:
            contents.extend(_prepare_file_parts(client, reference_images))
        contents.append(prompt)

        img_cfg_kwargs: Dict[str, Any] = {}
        if aspect_ratio:
            img_cfg_kwargs["aspect_ratio"] = aspect_ratio

        cfg = types.GenerateContentConfig(
            response_modalities=["IMAGE", "TEXT"],
            image_config=types.ImageConfig(**img_cfg_kwargs) if hasattr(types, "ImageConfig") and img_cfg_kwargs else None,
        )
        resp = client.models.generate_content(model=used_model, contents=contents, config=cfg)

        img_bytes: Optional[bytes] = None
        mime_type = "image/png"
        notes: List[str] = []
        for cand in getattr(resp, "candidates", []) or []:
            for part in getattr(getattr(cand, "content", None), "parts", []) or []:
                if getattr(part, "text", None):
                    notes.append(part.text)
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None) and not img_bytes:
                    raw = inline.data
                    img_bytes = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
                    mime_type = getattr(inline, "mime_type", mime_type) or mime_type

        if not img_bytes:
            return {
                "status": "error",
                "engine": "api",
                "message": "Model returned no image bytes.",
                "notes": "\n".join(notes),
            }

        ext = ".jpg" if "jpeg" in mime_type else (".webp" if "webp" in mime_type else ".png")
        out = output_path or os.path.join(
            get_media_dir(), f"image_{_slugify(prompt)}_{uuid.uuid4().hex[:6]}{ext}"
        )
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "wb") as f:
            f.write(img_bytes)

        return {
            "status": "success",
            "engine": "api",
            "model": used_model,
            "aspect_ratio": aspect_ratio,
            "output_path": out,
            "size_bytes": len(img_bytes),
            "notes": "\n".join(notes).strip() or None,
        }
    except Exception as e:
        return {"status": "error", "engine": "api", "message": sanitize_error(e)}


def generate_video_via_api(
    prompt: str,
    aspect_ratio: str = "16:9",
    first_frame: Optional[str] = None,
    duration: int = 8,
    model: Optional[str] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        client = _client()
        used_model = model or DEFAULT_VIDEO_MODEL
        kwargs: Dict[str, Any] = {
            "model": used_model,
            "prompt": prompt,
            "config": types.GenerateVideosConfig(
                aspect_ratio=aspect_ratio,
                duration_seconds=duration,
            ),
        }
        if first_frame and os.path.isfile(first_frame):
            with open(first_frame, "rb") as f:
                kwargs["image"] = types.Image(image_bytes=f.read(), mime_type=_detect_mime(first_frame))

        op = client.models.generate_videos(**kwargs)
        deadline = time.time() + 480
        while not op.done:
            if time.time() > deadline:
                return {"status": "error", "engine": "api", "message": "Video generation timed out."}
            time.sleep(8)
            op = client.operations.get(op)

        videos = getattr(getattr(op, "response", None), "generated_videos", None) or []
        if not videos:
            return {"status": "error", "engine": "api", "message": "Video operation finished with no output."}

        vid = videos[0].video
        out = output_path or os.path.join(
            get_media_dir(), f"video_{_slugify(prompt)}_{uuid.uuid4().hex[:6]}.mp4"
        )
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        client.files.download(file=vid)
        vid.save(out)
        return {
            "status": "success",
            "engine": "api",
            "model": used_model,
            "output_path": out,
            "size_bytes": os.path.getsize(out),
        }
    except Exception as e:
        return {"status": "error", "engine": "api", "message": sanitize_error(e)}


def transcribe_via_api(
    file_path: str,
    format: str = "srt",
    include_speakers: bool = True,
    include_timestamps: bool = True,
    language: Optional[str] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    try:
        client = _client()
        if not os.path.isfile(file_path):
            return {"status": "error", "message": f"File not found: {file_path}"}
        fmt = format.lower().strip()
        if fmt not in ("srt", "md", "txt", "json"):
            fmt = "srt"

        instructions = [
            f"Transcribe this media accurately in format: {fmt.upper()}.",
            "Preserve the original spoken language accurately." if not language else f"Target language: {language}.",
            "Include speaker labels (Speaker 1, Speaker 2, etc.)." if include_speakers else "Do not include speaker labels.",
            "Include accurate timestamps." if include_timestamps else "Omit timestamps.",
            "Output ONLY the clean transcript content with no extra preamble or markdown fences." if fmt == "srt" else "",
        ]
        prompt = " ".join(s for s in instructions if s)
        parts = _prepare_file_parts(client, [file_path]) + [prompt]

        used_model = DEFAULT_CHAT_MODEL if file_path.lower().endswith((".mp4", ".mov", ".mkv", ".webm")) else DEFAULT_TRANSCRIBE_MODEL
        try:
            resp = client.models.generate_content(model=used_model, contents=parts)
        except Exception:
            used_model = DEFAULT_CHAT_MODEL
            resp = client.models.generate_content(model=used_model, contents=parts)

        text = (resp.text or "").strip()
        base = os.path.splitext(os.path.basename(file_path))[0]
        out = output_path or os.path.join(get_media_dir(), f"{base}_transcript.{fmt}")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)

        return {
            "status": "success",
            "engine": "api",
            "model": used_model,
            "format": fmt,
            "output_path": out,
            "preview": text[:600],
        }
    except Exception as e:
        return {"status": "error", "engine": "api", "message": sanitize_error(e)}


def list_models_via_api(filter_text: Optional[str] = None, limit: int = 40) -> Dict[str, Any]:
    try:
        client = _client()
        models = []
        q = (filter_text or "").strip().lower()
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            display = getattr(m, "display_name", "") or ""
            if q and q not in name.lower() and q not in display.lower():
                continue
            models.append(
                {
                    "name": name,
                    "display_name": display,
                    "description": (getattr(m, "description", "") or "")[:140],
                }
            )
            if len(models) >= limit:
                break
        return {"status": "success", "engine": "api", "count": len(models), "models": models}
    except Exception as e:
        return {"status": "error", "engine": "api", "message": sanitize_error(e)}
