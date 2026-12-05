"""Fresh-install smoke (CI): `qubit start` prints its URL, /api/health and the page answer, the process exits cleanly."""
import re, subprocess, sys, threading, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
p = subprocess.Popen([sys.executable, "-m", "qubit", "start", "--no-browser"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
threading.Timer(90, p.kill).start()
try:
    url = next(m.group(0) for m in (re.search(r"http://\S+", line) for line in p.stdout) if m)
    base, token = url.split("/?t=")
    assert b'"ok"' in http.open(base + "/api/health", timeout=15).read().replace(b" ", b"")
    assert token in http.open(url, timeout=15).read().decode()
    assert http.open(base + "/vendor/monaco-editor/min/vs/loader.js", timeout=15).status == 200
    print("start smoke OK")
finally:
    p.terminate()
