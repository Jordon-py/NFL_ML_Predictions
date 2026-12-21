"""Exercise the built app against the local fixture server. Requires Playwright."""
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from playwright.sync_api import sync_playwright, expect

URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]


def serve(db):
    cmd = """from preview.server import create_app
import uvicorn, sys
from pathlib import Path
uvicorn.run(create_app(Path(sys.argv[1]),Path('frontend/dist')),host='127.0.0.1',port=8000,log_level='error')"""
    proc = subprocess.Popen([sys.executable, "-c", cmd, db], cwd=ROOT)
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError("Preview did not start")
        try:
            with socket.create_connection(("127.0.0.1",8000),timeout=.1):
                return proc
        except OSError:
            time.sleep(.1)
    proc.terminate()
    raise TimeoutError("Preview startup")


def enter(page, user):
    page.get_by_label("Email", exact=True).fill(user + "@example.test")
    page.get_by_role("button",name="Email me a code").press("Enter")
    page.get_by_label("Verification code").fill("123456")
    page.get_by_label("Verification code").press("Enter")


def nav(page, name):
    button = page.get_by_role("button",name="Menu",exact=True)
    if button.is_visible():
        button.click()
    page.get_by_role("link",name=name,exact=True).click()


def check(browser, db):
    server = serve(db)
    try:
        desktop = browser.new_context(viewport={"width":1366,"height":900})
        mobile = browser.new_context(viewport={"width":390,"height":844},is_mobile=True,has_touch=True)
        a,b = desktop.new_page(), mobile.new_page()
        problems = []
        for p in (a,b):
            p.set_default_timeout(6000)
            p.on("pageerror", lambda error: problems.append(str(error)))
            p.route("https://**/*",lambda route:route.abort())
        a.goto(URL+"/app?season=2026&week=16")
        enter(a,"a")
        expect(a.get_by_role("heading",name="Week 16 predictions")).to_be_visible()
        calls = []
        a.on("request",lambda req:calls.append(req.url))
        a.route("**/me/save",lambda route:route.fulfill(status=503,json={"detail":"test failure"}),times=1)
        a.get_by_role("button",name="Generate prediction").first.click()
        a.get_by_role("button",name="Retry save").click()
        expect(a.get_by_text("Pregame · Saved",exact=True)).to_have_count(1)
        assert sum(c.endswith("/me/forecast") for c in calls)==1
        nav(a, "Account")
        a.get_by_label("Display name").fill("Vegas")
        a.get_by_text("Save changes").click()
        expect(a.get_by_text("Display name saved.")).to_be_visible()
        server.terminate()
        server.wait()
        server = serve(db)
        b.goto(URL+"/history")
        enter(b,"a")
        expect(b.get_by_text("DEN@LV",exact=True)).to_be_visible()
        expect(b.get_by_text("Vegas",exact=True)).to_have_count(1)
        assert b.evaluate("document.documentElement.scrollWidth <= innerWidth")
        nav(b,"Predictions")
        expect(b.get_by_text("Pregame · Saved",exact=True)).to_have_count(1)
        b.get_by_role("button",name="Menu",exact=True).click()
        b.get_by_role("button",name="Sign out").click()
        enter(b,"b")
        expect(b.get_by_role("heading",name="Week 16 predictions")).to_be_visible()
        expect(b.get_by_role("button",name="Generate prediction")).to_have_count(4)
        nav(b,"History")
        expect(b.get_by_text("No saved predictions yet.")).to_be_visible()
        nav(b,"Overview")
        expect(b.get_by_text("Generate your first prediction",exact=False)).to_be_visible()
        a.reload()
        expect(a.get_by_label("Display name")).to_have_value("Vegas")
        nav(a,"Predictions")
        expect(a.get_by_text("Pregame · Saved",exact=True)).to_have_count(1)
        before=sum("/me/history" in c for c in calls)
        a.get_by_role("button",name="Predict remaining").click()
        expect(a.get_by_text("Pregame · Saved",exact=True)).to_have_count(4)
        nav(a,"Overview")
        expect(a.locator("dd").first).to_have_text("4")
        assert sum("/me/history" in c for c in calls)==before+1
        nav(a,"History")
        a.get_by_text("Clear saved history").click()
        a.get_by_text("Yes, clear history").click()
        expect(a.get_by_text("No saved predictions yet.")).to_be_visible()
        assert not problems,problems
        print("PASS: desktop and mobile, OTP, deep links, failed save/retry, batch refresh, account edits, restart, isolation, clear")
    except Exception:
        for p in (a,b):
            print(p.url, p.locator("body").inner_text()[:1100])
        print(problems)
        raise
    finally:
        server.terminate()
        server.wait()


if __name__=="__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as temp:
        browser = pw.chromium.launch(executable_path=None,headless=True)
        check(browser, Path(temp)/"test.sqlite")
        browser.close()
