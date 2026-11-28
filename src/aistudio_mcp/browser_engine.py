"""Browser-driven Google AI Studio Engine (Persistent Chrome Profile — Zero API Key Required).

Drives https://aistudio.google.com using a dedicated persistent Google Chrome profile at
`~/.google-ai-studio-mcp/chrome-profile` so you sign in once with your Google account and
run AI Studio Chat/Prompts, Speech (TTS), Image Generation, Video Generation, Music, and
Media Analysis directly from any MCP client.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

AISTUDIO_BASE = "https://aistudio.google.com"
AISTUDIO_CHAT_URL = f"{AISTUDIO_BASE}/prompts/new_chat"
AISTUDIO_SPEECH_URL = f"{AISTUDIO_BASE}/generate-speech"
AISTUDIO_MEDIA_URL = f"{AISTUDIO_BASE}/generate-media"
AISTUDIO_IMAGE_URL = f"{AISTUDIO_BASE}/generate-image"
AISTUDIO_VIDEO_URL = f"{AISTUDIO_BASE}/generate-video"


def get_profile_dir() -> str:
    """Returns the dedicated persistent Chrome profile directory for Google AI Studio."""
    default_dir = os.path.expanduser("~/.google-ai-studio-mcp/chrome-profile")
    profile_dir = os.environ.get("AISTUDIO_CHROME_PROFILE") or default_dir
    os.makedirs(profile_dir, exist_ok=True)
    return profile_dir


def get_media_dir() -> str:
    """Returns the output directory for generated audio, images, videos, and transcripts."""
    default_dir = os.path.expanduser("~/Downloads/google-ai-studio")
    media_dir = os.path.expanduser(os.environ.get("AISTUDIO_MEDIA_DIR") or default_dir)
    os.makedirs(media_dir, exist_ok=True)
    return media_dir


def get_debug_dir() -> str:
    d = os.path.join(get_media_dir(), "_debug")
    os.makedirs(d, exist_ok=True)
    return d


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:45] or "aistudio_output"


def _want_hidden(show_browser: Optional[bool] = None) -> bool:
    """Run Chrome offscreen unless AISTUDIO_SHOW_BROWSER=1 or show_browser=True."""
    if show_browser is not None:
        return not show_browser
    return os.getenv("AISTUDIO_SHOW_BROWSER", "").strip().lower() not in ("1", "true", "yes")


def _cleanup_stale_locks(profile_dir: str) -> None:
    for name in ("SingletonLock", "SingletonCookie", "SingletonSocket", "lockfile"):
        lock_file = os.path.join(profile_dir, name)
        if os.path.lexists(lock_file):
            try:
                os.remove(lock_file)
            except OSError:
                pass


def _launch_persistent_context(playwright: Any, hidden: bool = False):
    """Launches Google Chrome with the dedicated persistent profile."""
    profile_dir = get_profile_dir()
    _cleanup_stale_locks(profile_dir)

    hidden_args = (
        [
            "--window-position=-32000,-32000",
            "--window-size=1440,900",
            "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
        ]
        if hidden
        else ["--window-size=1360,880"]
    )

    context = playwright.chromium.launch_persistent_context(
        user_data_dir=profile_dir,
        channel="chrome",
        headless=False,
        chromium_sandbox=True,
        accept_downloads=True,
        locale="en-US",
        ignore_default_args=["--enable-automation"],
        extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
        viewport={"width": 1360, "height": 880},
        args=[
            "--disable-blink-features=AutomationControlled",
            "--no-first-run",
            "--no-default-browser-check",
            "--lang=en-US",
            *hidden_args,
        ],
    )
    return context


def _goto(page: Any, url: str, timeout: int = 60000) -> None:
    for attempt in range(3):
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=timeout)
            return
        except Exception as e:
            if "ERR_ABORTED" not in str(e) or attempt == 2:
                raise
            time.sleep(2.5)


def _is_logged_in(page: Any) -> bool:
    url = (page.url or "").lower()
    if "accounts.google.com" in url or "servicelogin" in url:
        return False
    if "aistudio.google.com" not in url:
        return False
    try:
        # Check for sign-in CTA vs active studio shell
        sign_in = page.locator(
            'a:has-text("Sign in"), button:has-text("Sign in"), button:has-text("Get started")'
        )
        shell = page.locator(
            'textarea, [contenteditable="true"], ms-prompt-input-wrapper, ms-chunk-input, '
            'ms-speech-prompt, button[aria-label*="Account"], img[alt*="Google Account"]'
        )
        if shell.count() > 0:
            return True
        if sign_in.count() > 0:
            return False
    except Exception:
        pass
    return "aistudio.google.com/prompts" in url or "aistudio.google.com/generate" in url


def _detect_account_email(page: Any) -> Optional[str]:
    try:
        label = page.evaluate(
            """() => {
                const el = document.querySelector('a[aria-label*="@"], button[aria-label*="@"], img[alt*="@"]');
                return el ? (el.getAttribute('aria-label') || el.getAttribute('alt') || '') : '';
            }"""
        )
        m = re.search(r"[\w.+-]+@[\w.-]+\.\w+", label or "")
        return m.group(0) if m else None
    except Exception:
        return None


def _dismiss_dialogs(page: Any) -> None:
    """Dismiss common first-run welcome / consent / cookie banners in AI Studio."""
    selectors = [
        'button:has-text("Got it")',
        'button:has-text("Accept")',
        'button:has-text("I agree")',
        'button:has-text("Continue")',
        'button:has-text("Close")',
        'button[aria-label="Close"]',
    ]
    for sel in selectors:
        try:
            btn = page.locator(sel).first
            if btn.is_visible(timeout=500):
                btn.click(timeout=1500)
                time.sleep(0.4)
        except Exception:
            pass


def _save_debug_screenshot(page: Any, tag: str) -> str:
    out = os.path.join(get_debug_dir(), f"{tag}_{int(time.time())}.png")
    try:
        page.screenshot(path=out, full_page=False)
    except Exception:
        pass
    return out


def _find_visible_input(page: Any, extra_selectors: Optional[List[str]] = None):
    candidates = (extra_selectors or []) + [
        'ms-prompt-input-wrapper textarea',
        'ms-autosize-textarea textarea',
        'textarea[aria-label*="prompt" i]',
        'textarea[placeholder*="Start typing" i]',
        'textarea[placeholder*="Type something" i]',
        'textarea[placeholder*="Enter" i]',
        'textarea[placeholder*="Describe" i]',
        'textarea',
        '[contenteditable="true"][role="textbox"]',
        'div[contenteditable="true"]',
    ]
    for sel in candidates:
        try:
            loc = page.locator(sel)
            count = loc.count()
            for i in range(min(count, 8)):
                el = loc.nth(i)
                if el.is_visible(timeout=400):
                    box = el.bounding_box()
                    if box and box["width"] >= 80 and box["height"] >= 20:
                        return el
        except Exception:
            continue
    return None


def _click_run_button(page: Any, fallback_ctrl_enter: bool = True) -> bool:
    selectors = [
        'button[aria-label="Run"]',
        'button[aria-label*="Run" i]',
        'run-button button',
        'ms-run-button button',
        'button:has-text("Run")',
        'button:has-text("Generate")',
        'button:has-text("Create")',
    ]
    for sel in selectors:
        try:
            loc = page.locator(sel)
            for i in range(min(loc.count(), 5)):
                btn = loc.nth(i)
                if btn.is_visible(timeout=500) and btn.is_enabled(timeout=500):
                    btn.click(timeout=3000)
                    return True
        except Exception:
            continue
    if fallback_ctrl_enter:
        try:
            page.keyboard.press("Control+Enter")
            return True
        except Exception:
            pass
    return False


def _attach_files_to_page(page: Any, files: List[str]) -> List[str]:
    attached: List[str] = []
    valid = [os.path.abspath(f) for f in files if f and os.path.isfile(f)]
    if not valid:
        return attached

    # Try direct file inputs first, otherwise click the '+' / attach button to reveal one
    file_input = page.locator('input[type="file"]').first
    if file_input.count() == 0:
        for sel in [
            'button[aria-label*="Insert" i]',
            'button[aria-label*="Add" i]',
            'button[aria-label*="Upload" i]',
            'button:has-text("Upload")',
            'button:has-text("My Drive")',
        ]:
            try:
                btn = page.locator(sel).first
                if btn.is_visible(timeout=600):
                    btn.click(timeout=2000)
                    time.sleep(0.8)
                    if page.locator('input[type="file"]').count() > 0:
                        break
            except Exception:
                continue

    file_input = page.locator('input[type="file"]').first
    if file_input.count() > 0:
        file_input.set_input_files(valid)
        attached = valid
        time.sleep(3)
    return attached


def _extract_blob_or_data_bytes(page: Any, src: str) -> Optional[bytes]:
    if not src:
        return None
    if src.startswith("data:"):
        m = re.match(r"data:[^;]+;base64,(.+)", src, re.S)
        if m:
            return base64.b64decode(m.group(1))
        return None
    try:
        b64 = page.evaluate(
            """async (url) => {
                const res = await fetch(url);
                if (!res.ok) return null;
                const buf = await res.arrayBuffer();
                const bytes = new Uint8Array(buf);
                let binary = '';
                const chunk = 0x8000;
                for (let i = 0; i < bytes.length; i += chunk) {
                    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
                }
                return btoa(binary);
            }""",
            src,
        )
        return base64.b64decode(b64) if b64 else None
    except Exception:
        return None


def _try_download_button(page: Any, target_path: str, timeout_ms: int = 12000) -> Optional[str]:
    selectors = [
        'button[aria-label*="Download" i]',
        'a[download]',
        'button:has-text("Download")',
        'mat-icon:has-text("download")',
    ]
    for sel in selectors:
        try:
            loc = page.locator(sel)
            if loc.count() == 0:
                continue
            btn = loc.last
            if not btn.is_visible(timeout=600):
                continue
            with page.expect_download(timeout=timeout_ms) as dl_info:
                btn.click(timeout=3000)
            dl = dl_info.value
            suggested = dl.suggested_filename or ""
            ext = os.path.splitext(suggested)[1]
            final_path = target_path
            if ext and not final_path.lower().endswith(ext.lower()):
                final_path = os.path.splitext(final_path)[0] + ext
            os.makedirs(os.path.dirname(os.path.abspath(final_path)), exist_ok=True)
            dl.save_as(final_path)
            return final_path
        except Exception:
            continue
    return None


def _select_model_in_sidebar(page: Any, model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    try:
        # Click model selector trigger in right panel or top header
        for sel in [
            'ms-model-selector button',
            'button[aria-label*="model" i]',
            '[data-test-id*="model"] button',
            'button.model-selector-card',
        ]:
            btn = page.locator(sel).first
            if btn.is_visible(timeout=600):
                btn.click(timeout=2000)
                time.sleep(0.8)
                break
        opt = page.locator(f'text=/{re.escape(model_name)}/i').first
        if opt.is_visible(timeout=2000):
            opt.click(timeout=2000)
            time.sleep(0.6)
            return True
    except Exception:
        pass
    return False


def login_and_verify_aistudio_session(wait_seconds: int = 120) -> Dict[str, Any]:
    """Opens Google AI Studio in a visible Chrome window so the user can sign in once."""
    from playwright.sync_api import sync_playwright

    wait_seconds = max(15, min(wait_seconds, 140))
    profile_dir = get_profile_dir()
    with sync_playwright() as p:
        context = _launch_persistent_context(p, hidden=False)
        try:
            page = context.pages[0] if context.pages else context.new_page()
            try:
                page.bring_to_front()
            except Exception:
                pass
            _goto(page, AISTUDIO_CHAT_URL)
            time.sleep(3)

            deadline = time.time() + max(15, wait_seconds)
            while time.time() < deadline:
                _dismiss_dialogs(page)
                if _is_logged_in(page):
                    time.sleep(2)
                    email = _detect_account_email(page)
                    return {
                        "status": "signed_in",
                        "account": email,
                        "url": page.url,
                        "profile_dir": profile_dir,
                        "message": (
                            f"Signed in to Google AI Studio{f' ({email})' if email else ''}. "
                            "Your session is saved and all AI Studio browser tools are ready."
                        ),
                    }
                time.sleep(2)

            shot = _save_debug_screenshot(page, "login_timeout")
            return {
                "status": "not_signed_in",
                "url": page.url,
                "profile_dir": profile_dir,
                "ui_screenshot": shot,
                "message": "Timed out waiting for Google AI Studio sign-in. Run `aistudio_browser_login` again and finish signing in.",
            }
        finally:
            context.close()


def inspect_aistudio_ui(route: str = "/prompts/new_chat", show_browser: bool = False) -> Dict[str, Any]:
    """Diagnostics helper: visits an AI Studio route, captures a screenshot, and lists visible inputs/buttons."""
    from playwright.sync_api import sync_playwright

    target_url = route if route.startswith("http") else f"{AISTUDIO_BASE}/{route.lstrip('/')}"
    with sync_playwright() as p:
        context = _launch_persistent_context(p, hidden=not show_browser)
        try:
            page = context.pages[0] if context.pages else context.new_page()
            _goto(page, target_url)
            time.sleep(4)
            _dismiss_dialogs(page)
            shot = _save_debug_screenshot(page, "inspect")
            summary = page.evaluate(
                """() => {
                    const vis = (el) => {
                        const r = el.getBoundingClientRect();
                        return r.width > 10 && r.height > 10;
                    };
                    const buttons = [...document.querySelectorAll('button')].filter(vis).slice(0, 40).map(b => ({
                        text: (b.innerText || '').trim().slice(0, 60),
                        aria: b.getAttribute('aria-label') || ''
                    }));
                    const inputs = [...document.querySelectorAll('textarea, input, [contenteditable="true"]')].filter(vis).slice(0, 20).map(i => ({
                        tag: i.tagName.toLowerCase(),
                        type: i.getAttribute('type') || '',
                        placeholder: i.getAttribute('placeholder') || '',
                        aria: i.getAttribute('aria-label') || ''
                    }));
                    return { title: document.title, url: location.href, buttons, inputs };
                }"""
            )
            return {
                "status": "ok",
                "logged_in": _is_logged_in(page),
                "account": _detect_account_email(page),
                "ui_screenshot": shot,
                **summary,
            }
        finally:
            context.close()


def run_prompt_via_browser(
    prompt: str,
    model: Optional[str] = None,
    system_instruction: Optional[str] = None,
    files: Optional[List[str]] = None,
    google_search: bool = False,
    wait_timeout: int = 180,
) -> Dict[str, Any]:
    """Runs a prompt in Google AI Studio chat (`aistudio.google.com/prompts/new_chat`)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        context = _launch_persistent_context(p, hidden=_want_hidden())
        try:
            page = context.pages[0] if context.pages else context.new_page()
            _goto(page, AISTUDIO_CHAT_URL)
            time.sleep(3)
            _dismiss_dialogs(page)

            if not _is_logged_in(page):
                shot = _save_debug_screenshot(page, "chat_not_logged_in")
                return {
                    "status": "login_required",
                    "ui_screenshot": shot,
                    "message": "Not signed in to Google AI Studio. Call `aistudio_browser_login` once first.",
                }

            account = _detect_account_email(page)
            if model:
                _select_model_in_sidebar(page, model)

            if system_instruction:
                try:
                    sys_box = page.locator(
                        'textarea[aria-label*="System" i], textarea[placeholder*="System" i]'
                    ).first
                    if sys_box.is_visible(timeout=1000):
                        sys_box.fill(system_instruction)
                except Exception:
                    pass

            if google_search:
                try:
                    toggle = page.locator(
                        'button[role="switch"][aria-label*="Google Search" i], '
                        'mat-slide-toggle:has-text("Google Search") button'
                    ).first
                    if toggle.is_visible(timeout=1000) and toggle.get_attribute("aria-checked") != "true":
                        toggle.click(timeout=2000)
                except Exception:
                    pass

            attached = _attach_files_to_page(page, files or [])

            prompt_box = _find_visible_input(page)
            if not prompt_box:
                shot = _save_debug_screenshot(page, "chat_no_input")
                return {
                    "status": "error",
                    "ui_screenshot": shot,
                    "message": "Could not locate the prompt input box in Google AI Studio.",
                }

            prompt_box.click()
            try:
                prompt_box.fill(prompt)
            except Exception:
                page.keyboard.insert_text(prompt)
            time.sleep(0.5)

            _click_run_button(page, fallback_ctrl_enter=True)

            # Wait for model turn to appear and finish streaming
            deadline = time.time() + max(30, wait_timeout)
            last_text = ""
            stable_ticks = 0
            while time.time() < deadline:
                time.sleep(2)
                state = page.evaluate(
                    """() => {
                        const stopBtn = document.querySelector('button[aria-label*="Stop" i], button:has(mat-icon)');
                        const isStopping = [...document.querySelectorAll('button')].some(
                            b => /stop/i.test(b.innerText || b.getAttribute('aria-label') || '') && b.offsetParent !== null
                        );
                        const turns = [...document.querySelectorAll(
                            'ms-chat-turn .model-prompt-container, ms-chat-turn[data-turn-role="Model"], .turn-content, ms-cmark-node'
                        )];
                        const texts = turns.map(t => (t.innerText || '').trim()).filter(Boolean);
                        const response = texts.length ? texts[texts.length - 1] : '';
                        return { isStopping, response };
                    }"""
                )
                cur_text = state.get("response", "")
                if cur_text and cur_text != prompt.strip():
                    if cur_text == last_text and not state.get("isStopping"):
                        stable_ticks += 1
                        if stable_ticks >= 2:
                            break
                    else:
                        stable_ticks = 0
                        last_text = cur_text

            if not last_text:
                shot = _save_debug_screenshot(page, "chat_empty_response")
                return {
                    "status": "error",
                    "account": account,
                    "ui_screenshot": shot,
                    "message": "Prompt ran, but no response text was captured before timeout.",
                }

            return {
                "status": "success",
                "engine": "browser",
                "account": account,
                "url": page.url,
                "attached_files": attached,
                "text": last_text,
            }
        finally:
            context.close()


def generate_speech_via_browser(
    text: str,
    voice: str = "Kore",
    style_instructions: Optional[str] = None,
    multi_speaker: Optional[Dict[str, str]] = None,
    output_path: Optional[str] = None,
    wait_timeout: int = 180,
) -> Dict[str, Any]:
    """Generates TTS voiceover using Google AI Studio Speech Generation (`aistudio.google.com/generate-speech`)."""
    from playwright.sync_api import sync_playwright

    out_path = output_path or os.path.join(
        get_media_dir(), f"speech_{_slugify(text)}_{uuid.uuid4().hex[:6]}.wav"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    captured_audio: List[Tuple[str, bytes]] = []

    with sync_playwright() as p:
        context = _launch_persistent_context(p, hidden=_want_hidden())
        try:
            page = context.pages[0] if context.pages else context.new_page()

            def on_response(resp: Any) -> None:
                try:
                    ct = (resp.headers.get("content-type") or "").lower()
                    if ct.startswith("audio/") and resp.status == 200:
                        body = resp.body()
                        if len(body) > 2048:
                            captured_audio.append((ct, body))
                except Exception:
                    pass

            page.on("response", on_response)
            _goto(page, AISTUDIO_SPEECH_URL)
            time.sleep(3.5)
            _dismiss_dialogs(page)

            if not _is_logged_in(page):
                shot = _save_debug_screenshot(page, "speech_not_logged_in")
                return {
                    "status": "login_required",
                    "ui_screenshot": shot,
                    "message": "Not signed in to Google AI Studio. Call `aistudio_browser_login` once first.",
                }

            account = _detect_account_email(page)

            # Switch Single-speaker vs Multi-speaker mode if requested
            if multi_speaker:
                try:
                    ms_btn = page.locator('button:has-text("Multi-speaker"), [role="tab"]:has-text("Multi-speaker")').first
                    if ms_btn.is_visible(timeout=1500):
                        ms_btn.click(timeout=2000)
                        time.sleep(0.6)
                except Exception:
                    pass
            else:
                try:
                    ss_btn = page.locator('button:has-text("Single-speaker"), [role="tab"]:has-text("Single-speaker")').first
                    if ss_btn.is_visible(timeout=1000):
                        ss_btn.click(timeout=2000)
                        time.sleep(0.5)
                except Exception:
                    pass

            # Select voice in Single-speaker mode if dropdown is present
            if voice and not multi_speaker:
                try:
                    voice_trigger = page.locator(
                        'mat-select[aria-label*="Voice" i], button[aria-label*="Voice" i], ms-voice-selector mat-select'
                    ).first
                    if voice_trigger.is_visible(timeout=1200):
                        voice_trigger.click(timeout=2000)
                        time.sleep(0.5)
                        opt = page.locator(f'mat-option:has-text("{voice}"), [role="option"]:has-text("{voice}")').first
                        if opt.is_visible(timeout=1500):
                            opt.click(timeout=2000)
                            time.sleep(0.4)
                except Exception:
                    pass

            # Fill style instructions if field exists
            if style_instructions:
                try:
                    style_box = page.locator(
                        'textarea[placeholder*="style" i], textarea[aria-label*="style" i], '
                        'input[placeholder*="style" i], textarea[placeholder*="Read aloud" i]'
                    ).first
                    if style_box.is_visible(timeout=1000):
                        style_box.fill(style_instructions)
                except Exception:
                    pass

            # Fill main script textarea (prefer the largest visible textarea on the speech page)
            textareas = page.locator("textarea")
            target_box = None
            best_area = 0.0
            for i in range(min(textareas.count(), 10)):
                ta = textareas.nth(i)
                try:
                    if ta.is_visible(timeout=300):
                        box = ta.bounding_box()
                        if box and (box["width"] * box["height"]) > best_area:
                            best_area = box["width"] * box["height"]
                            target_box = ta
                except Exception:
                    continue

            if not target_box:
                target_box = _find_visible_input(page)

            if not target_box:
                shot = _save_debug_screenshot(page, "speech_no_input")
                return {
                    "status": "error",
                    "ui_screenshot": shot,
                    "message": "Could not locate script text box on Google AI Studio Speech page.",
                }

            target_box.click()
            try:
                target_box.fill(text)
            except Exception:
                page.keyboard.insert_text(text)
            time.sleep(0.6)

            existing_audio_srcs = set(
                page.evaluate("() => [...document.querySelectorAll('audio')].map(a => a.currentSrc || a.src).filter(Boolean)")
            )

            _click_run_button(page, fallback_ctrl_enter=True)

            deadline = time.time() + max(30, wait_timeout)
            saved_path: Optional[str] = None

            while time.time() < deadline:
                time.sleep(2)
                # 1) Check for new <audio> element
                srcs = page.evaluate(
                    "() => [...document.querySelectorAll('audio')].map(a => a.currentSrc || a.src).filter(Boolean)"
                )
                new_srcs = [s for s in srcs if s not in existing_audio_srcs]
                if new_srcs:
                    dl_path = _try_download_button(page, out_path)
                    if dl_path:
                        saved_path = dl_path
                        break
                    raw = _extract_blob_or_data_bytes(page, new_srcs[-1])
                    if raw and len(raw) > 1024:
                        with open(out_path, "wb") as f:
                            f.write(raw)
                        saved_path = out_path
                        break

                # 2) Check intercepted audio network response
                if captured_audio:
                    ct, raw = captured_audio[-1]
                    ext = ".mp3" if "mpeg" in ct else (".ogg" if "ogg" in ct else ".wav")
                    final = out_path if out_path.lower().endswith(ext) else os.path.splitext(out_path)[0] + ext
                    with open(final, "wb") as f:
                        f.write(raw)
                    saved_path = final
                    break

            if not saved_path:
                shot = _save_debug_screenshot(page, "speech_timeout")
                return {
                    "status": "error",
                    "account": account,
                    "ui_screenshot": shot,
                    "message": "Speech generation did not produce a downloadable audio clip before timeout. Check ui_screenshot.",
                }

            return {
                "status": "success",
                "engine": "browser",
                "account": account,
                "voice": voice,
                "output_path": saved_path,
                "size_bytes": os.path.getsize(saved_path),
            }
        finally:
            context.close()


def generate_media_via_browser(
    prompt: str,
    media_kind: str = "image",
    aspect_ratio: str = "1:1",
    reference_files: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    wait_timeout: int = 300,
) -> Dict[str, Any]:
    """Generates image, video, or music in Google AI Studio Media Studio via persistent Chrome session."""
    from playwright.sync_api import sync_playwright

    ext_default = {"image": ".png", "video": ".mp4", "music": ".wav"}.get(media_kind, ".png")
    out_path = output_path or os.path.join(
        get_media_dir(), f"{media_kind}_{_slugify(prompt)}_{uuid.uuid4().hex[:6]}{ext_default}"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    route_map = {
        "image": [AISTUDIO_IMAGE_URL, AISTUDIO_MEDIA_URL, AISTUDIO_CHAT_URL],
        "video": [AISTUDIO_VIDEO_URL, AISTUDIO_MEDIA_URL],
        "music": [f"{AISTUDIO_BASE}/generate-music", AISTUDIO_MEDIA_URL],
    }
    captured_bin: List[Tuple[str, bytes]] = []

    with sync_playwright() as p:
        context = _launch_persistent_context(p, hidden=_want_hidden())
        try:
            page = context.pages[0] if context.pages else context.new_page()

            def on_response(resp: Any) -> None:
                try:
                    ct = (resp.headers.get("content-type") or "").lower()
                    if resp.status != 200:
                        return
                    if media_kind == "image" and ct.startswith("image/") and "icon" not in ct:
                        b = resp.body()
                        if len(b) > 25000:
                            captured_bin.append((ct, b))
                    elif media_kind == "video" and ct.startswith("video/"):
                        b = resp.body()
                        if len(b) > 50000:
                            captured_bin.append((ct, b))
                    elif media_kind == "music" and ct.startswith("audio/"):
                        b = resp.body()
                        if len(b) > 10000:
                            captured_bin.append((ct, b))
                except Exception:
                    pass

            page.on("response", on_response)

            prompt_box = None
            for url in route_map.get(media_kind, [AISTUDIO_MEDIA_URL]):
                _goto(page, url)
                time.sleep(3)
                _dismiss_dialogs(page)
                if not _is_logged_in(page):
                    shot = _save_debug_screenshot(page, f"{media_kind}_not_logged_in")
                    return {
                        "status": "login_required",
                        "ui_screenshot": shot,
                        "message": "Not signed in to Google AI Studio. Call `aistudio_browser_login` once first.",
                    }
                prompt_box = _find_visible_input(page)
                if prompt_box:
                    break

            account = _detect_account_email(page)
            if not prompt_box:
                shot = _save_debug_screenshot(page, f"{media_kind}_no_input")
                return {
                    "status": "error",
                    "account": account,
                    "url": page.url,
                    "ui_screenshot": shot,
                    "message": f"Could not find prompt input for {media_kind} in Google AI Studio. Inspect ui_screenshot.",
                }

            # Select aspect ratio button/option if visible
            if aspect_ratio:
                try:
                    ar_btn = page.locator(f'button:has-text("{aspect_ratio}"), [role="option"]:has-text("{aspect_ratio}")').first
                    if ar_btn.is_visible(timeout=800):
                        ar_btn.click(timeout=1500)
                        time.sleep(0.4)
                except Exception:
                    pass

            _attach_files_to_page(page, reference_files or [])

            existing_media = set(
                page.evaluate(
                    """(kind) => {
                        const sel = kind === 'video' ? 'video, video source' : (kind === 'music' ? 'audio' : 'img');
                        return [...document.querySelectorAll(sel)].map(e => e.currentSrc || e.src).filter(Boolean);
                    }""",
                    media_kind,
                )
            )

            prompt_box.click()
            try:
                prompt_box.fill(prompt)
            except Exception:
                page.keyboard.insert_text(prompt)
            time.sleep(0.6)

            _click_run_button(page, fallback_ctrl_enter=True)

            deadline = time.time() + max(45, wait_timeout)
            saved_path: Optional[str] = None

            while time.time() < deadline:
                time.sleep(2.5)
                cur_media = page.evaluate(
                    """(kind) => {
                        if (kind === 'image') {
                            return [...document.querySelectorAll('img')]
                                .filter(i => i.naturalWidth >= 256 && i.naturalHeight >= 256)
                                .map(i => i.currentSrc || i.src).filter(Boolean);
                        }
                        const sel = kind === 'video' ? 'video, video source' : 'audio';
                        return [...document.querySelectorAll(sel)].map(e => e.currentSrc || e.src).filter(Boolean);
                    }""",
                    media_kind,
                )
                new_items = [s for s in cur_media if s not in existing_media]
                if new_items:
                    dl_path = _try_download_button(page, out_path)
                    if dl_path:
                        saved_path = dl_path
                        break
                    raw = _extract_blob_or_data_bytes(page, new_items[-1])
                    if raw and len(raw) > 5000:
                        with open(out_path, "wb") as f:
                            f.write(raw)
                        saved_path = out_path
                        break

                if captured_bin:
                    ct, raw = captured_bin[-1]
                    ext = ext_default
                    if "jpeg" in ct or "jpg" in ct:
                        ext = ".jpg"
                    elif "webp" in ct:
                        ext = ".webp"
                    elif "mpeg" in ct:
                        ext = ".mp3"
                    final = out_path if out_path.lower().endswith(ext) else os.path.splitext(out_path)[0] + ext
                    with open(final, "wb") as f:
                        f.write(raw)
                    saved_path = final
                    break

            if not saved_path:
                shot = _save_debug_screenshot(page, f"{media_kind}_timeout")
                return {
                    "status": "error",
                    "account": account,
                    "url": page.url,
                    "ui_screenshot": shot,
                    "message": f"No {media_kind} output was captured before timeout. Check ui_screenshot or try use_browser=False.",
                }

            return {
                "status": "success",
                "engine": "browser",
                "media_kind": media_kind,
                "account": account,
                "output_path": saved_path,
                "size_bytes": os.path.getsize(saved_path),
            }
        finally:
            context.close()
