"""Can this node reach the Gemini API? Run inside a job: `uv run python infra/check_egress.py`.

Without a key this only checks network reachability: any HTTP reply (even 403) means egress works.
"""
import urllib.error
import urllib.request

URL = "https://generativelanguage.googleapis.com/v1beta/models"
try:
    urllib.request.urlopen(URL, timeout=15)
    print("egress OK")
except urllib.error.HTTPError as e:
    print(f"egress OK (HTTP {e.code}, no key sent)")
except Exception as e:
    print(f"egress FAILED: {e!r}")
