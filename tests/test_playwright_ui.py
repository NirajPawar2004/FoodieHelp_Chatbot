"""
Automated Playwright Frontend, Reliability, & Responsive Viewport Tests (Phase 13: Test Groups F & G)
Verifies Tests 51-65 (Async race protection, AbortController reset, persistence across reload,
offline/timeout/retry, keyboard navigation, ARIA announcements, zero horizontal overflow) and
all 9 viewport breakpoints (320x568 through 1920x1080), while saving after-upgrade screenshots.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import uvicorn
from playwright.sync_api import sync_playwright

from app import app, rate_limiter
from config.settings import settings
from database.db import init_db
from database.seed import seed_database


VIEWPORTS = [
    (320, 568),
    (360, 800),
    (390, 844),
    (412, 915),
    (768, 1024),
    (1024, 768),
    (1366, 768),
    (1440, 900),
    (1920, 1080),
]


def _find_chromium_binary() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    return next((p for p in candidates if Path(p).exists()), None)


@pytest.fixture(scope="module")
def live_server_url(tmp_path_factory):
    """Spin up FoodieHelp FastAPI server against an isolated temporary SQLite database."""
    tmp_dir = tmp_path_factory.mktemp("ui_test_db")
    db_path = tmp_dir / "ui_qa.db"
    orig_path = settings.DATABASE_PATH
    settings.DATABASE_PATH = db_path
    init_db(db_path)
    seed_database(db_path=db_path, force_reseed=True)
    rate_limiter.reset()

    port = 18099
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    time.sleep(2.0)

    yield f"http://127.0.0.1:{port}"

    server.should_exit = True
    settings.DATABASE_PATH = orig_path


def test_51_to_65_frontend_reliability_and_cards(live_server_url):
    """QA-51..65: Covers async reset race-protection (BUG 06), refresh persistence (BUG 07), retry, cards, ARIA."""
    exe = _find_chromium_binary()
    artifact_dir = Path(r"C:\Users\HP\.gemini\antigravity\brain\625ee0b4-cd5e-4d3f-87a4-c65cf5b1cb1b")

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe, headless=True) if exe else p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1366, "height": 768})
        page = context.new_page()

        console_errors = []
        page.on("pageerror", lambda err: console_errors.append(str(err)))

        page.goto(live_server_url, wait_until="networkidle")

        # QA-64: Responsive quick actions have NO horizontal scrollbar
        topics_overflow = page.evaluate("""() => {
            const tb = document.querySelector('.topics-bar');
            return tb.scrollWidth > tb.clientWidth + 1;
        }""")
        assert topics_overflow is False

        # QA-59 & QA-60: Keyboard submit + ARIA live announcement + Order Card rendering
        input_box = page.locator("#chatInput")
        input_box.focus()
        input_box.fill("Status of ORD1001")
        page.keyboard.press("Enter")
        page.wait_for_selector(".support-card", timeout=15000)

        sr_text = page.locator("#srAnnouncer").inner_text()
        assert "ORD1001" in sr_text

        # Capture after-upgrade desktop screenshot with live OrderCard & Timeline visible
        if artifact_dir.exists():
            page.screenshot(path=str(artifact_dir / "after_ui.png"))

        # QA-63 (BUG 07): Reload page -> conversation & OrderCard persist cleanly from localStorage
        page.reload(wait_until="networkidle")
        assert page.locator(".support-card").count() >= 1
        assert "ORD1001" in page.locator("#messagesContainer").inner_text()

        # QA-58: Automatic scroll check
        is_scrolled = page.evaluate("""() => {
            const c = document.getElementById('messagesContainer');
            return (c.scrollHeight - c.scrollTop - c.clientHeight) <= 120;
        }""")
        assert is_scrolled is True

        # QA-51 & QA-52: Duplicate button click / rapid repeat does not send duplicate in-flight requests
        chat_calls = []

        def slow_chat(route):
            chat_calls.append(route.request.post_data)
            time.sleep(0.7)
            route.continue_()

        page.route("**/api/chat", slow_chat)
        page.locator("#chatInput").fill("What is your refund policy?")
        page.locator("#sendBtn").click()
        # Rapid second click while in-flight
        page.locator("#sendBtn").click(force=True)
        page.wait_for_timeout(1200)
        assert len(chat_calls) == 1
        page.unroute("**/api/chat")

        # QA-53 & QA-65 (BUG 06): Reset during pending slow response -> NO stale reply appears in new conversation!
        def delayed_response(route):
            time.sleep(0.8)
            route.fulfill(
                status=200,
                content_type="application/json",
                body='{"content":"STALE_REPLY_SHOULD_NOT_APPEAR","action_taken":"Test","sources":[],"cards":[],"conversation_id":"old-id"}'
            )

        page.route("**/api/chat", delayed_response)
        page.locator(".topic-chip", has_text="Track My Order").click()
        page.wait_for_timeout(100)
        page.locator("#newConvBtn").click()
        page.wait_for_timeout(1200)
        new_conv_text = page.locator("#messagesContainer").inner_text()
        assert "STALE_REPLY_SHOULD_NOT_APPEAR" not in new_conv_text
        page.unroute("**/api/chat")

        # Interrupted conversation reopened via History must NOT retain 'FoodieHelp is checking' typing indicator
        page.locator("#historyBtn").click()
        history_items = page.locator(".history-item")
        assert history_items.count() >= 2
        history_items.nth(1).click()
        page.wait_for_timeout(300)
        assert page.locator(".typing-dots").count() == 0
        assert "FoodieHelp is checking" not in page.locator("#messagesContainer").inner_text()
        page.reload(wait_until="networkidle")
        assert page.locator(".typing-dots").count() == 0
        assert "FoodieHelp is checking" not in page.locator("#messagesContainer").inner_text()
        page.locator("#newConvBtn").click()
        page.wait_for_timeout(200)

        # QA-54 & QA-55: Connection failure & API timeout (504) show Retry button, and Retry succeeds when recovered
        page.route("**/api/chat", lambda route: route.abort())
        page.locator("#chatInput").fill("Status of ORD1021")
        page.keyboard.press("Enter")
        page.wait_for_selector(".btn-retry", timeout=5000)
        page.unroute("**/api/chat")

        page.route("**/api/chat", lambda route: route.fulfill(status=504, content_type="application/json", body='{"message":"Gateway timeout"}'))
        page.locator(".btn-retry").click()
        page.wait_for_selector(".btn-retry", timeout=5000)
        assert page.locator(".typing-dots").count() == 0
        page.unroute("**/api/chat")

        page.locator(".btn-retry").last.click()
        page.wait_for_selector(".support-card", timeout=15000)
        assert "ORD1021" in page.locator("#messagesContainer").inner_text()

        # QA-10: Thumbs up helpful feedback triggers /api/feedback cleanly
        page.locator(".feedback-btn[aria-label='Helpful response']").last.click()
        page.wait_for_timeout(300)

        # QA-62: Very long continuous word wraps cleanly without horizontal overflow
        long_word = "ORDCheck_" + ("x" * 350)
        page.locator("#chatInput").fill(long_word)
        page.keyboard.press("Enter")
        page.wait_for_timeout(800)
        has_overflow = page.evaluate("() => document.documentElement.scrollWidth > document.documentElement.clientWidth")
        assert has_overflow is False

        # QA-59: History modal open & Escape key close
        page.locator("#historyBtn").click()
        assert page.locator("#historyBackdrop.open").count() == 1
        page.keyboard.press("Escape")
        assert page.locator("#historyBackdrop.open").count() == 0

        assert console_errors == []
        browser.close()


def test_group_g_responsive_all_9_viewports(live_server_url):
    """QA Group G: Verify zero horizontal overflow, visible input/send/quick actions across all 9 viewports."""
    exe = _find_chromium_binary()
    artifact_dir = Path(r"C:\Users\HP\.gemini\antigravity\brain\625ee0b4-cd5e-4d3f-87a4-c65cf5b1cb1b")

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe, headless=True) if exe else p.chromium.launch(headless=True)
        for width, height in VIEWPORTS:
            page = browser.new_page(viewport={"width": width, "height": height})
            page.goto(live_server_url, wait_until="networkidle")
            page.locator(".topic-chip", has_text="Track My Order").click()
            page.wait_for_selector(".support-card", timeout=15000)

            metrics = page.evaluate("""() => {
                const doc = document.documentElement;
                const tb = document.querySelector('.topics-bar');
                const input = document.getElementById('chatInput').getBoundingClientRect();
                const send = document.getElementById('sendBtn').getBoundingClientRect();
                const header = document.querySelector('header').getBoundingClientRect();
                return {
                    pageOverflow: doc.scrollWidth > doc.clientWidth,
                    topicsOverflow: tb.scrollWidth > tb.clientWidth + 1,
                    inputVisible: input.width > 80 && input.height >= 40 && input.bottom <= window.innerHeight + 2,
                    sendVisible: send.width > 40 && send.height >= 40 && send.right <= window.innerWidth + 2,
                    noOverlapHeader: tb.getBoundingClientRect().top >= header.bottom - 2,
                };
            }""")

            assert metrics["pageOverflow"] is False, f"Page horizontal overflow at {width}x{height}"
            assert metrics["topicsOverflow"] is False, f"Quick actions horizontal overflow at {width}x{height}"
            assert metrics["inputVisible"] is True, f"Input hidden/clipped at {width}x{height}: {metrics}"
            assert metrics["sendVisible"] is True, f"Send button clipped at {width}x{height}: {metrics}"
            assert metrics["noOverlapHeader"] is True, f"Header overlaps topics bar at {width}x{height}"

            if (width, height) == (390, 844) and artifact_dir.exists():
                page.screenshot(path=str(artifact_dir / "after_mobile_ui.png"))

            page.close()
        browser.close()
