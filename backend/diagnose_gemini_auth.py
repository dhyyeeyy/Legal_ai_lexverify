"""
diagnose_gemini_auth.py
------------------------
Run this on your Windows machine, in the same terminal/venv where
you run `uvicorn main:app`, from the `D:\\LexVerify_backend\\backend` folder:

    python diagnose_gemini_auth.py

It does two things:
  1. Prints any environment variables that could force the google-genai
     SDK into Vertex AI (OAuth) mode instead of API-key mode.
  2. Tests your first Gemini key directly against the raw REST endpoint,
     completely bypassing the SDK — this tells us definitively whether
     the key itself is valid or whether the SDK/environment is at fault.
"""

import os
import urllib.request
import urllib.error
import json

print("=" * 60)
print("STEP 1 — Environment variables that can force Vertex AI mode")
print("=" * 60)

suspects = [
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
]

found_any = False
for var in suspects:
    val = os.environ.get(var)
    if val:
        found_any = True
        # Don't print full credential paths/keys in case they're sensitive-looking
        display = val if len(val) < 15 else f"{val[:6]}...{val[-4:]}"
        print(f"  ⚠️  {var} = {display}")
    else:
        print(f"  ✅ {var} is not set")

if found_any:
    print("\n  → One or more of these ARE set. Any of them can cause the")
    print("    google-genai SDK to silently switch to Vertex AI (OAuth) mode,")
    print("    ignoring the api_key you pass explicitly in code.")
else:
    print("\n  → None of these are set. Vertex-mode auto-switch is unlikely")
    print("    to be the cause — the problem is more likely the key itself")
    print("    or how api_keys.txt / GEMINI_API_KEYS is being loaded.")

print()
print("=" * 60)
print("STEP 2 — Testing your first Gemini key directly via raw REST call")
print("=" * 60)

# Load the same way main.py does, but just grab the first usable key
key = None
try:
    with open("api_keys.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                key = line
                break
except FileNotFoundError:
    pass

if not key:
    env_keys = os.getenv("GEMINI_API_KEYS", "")
    parts = env_keys.split(";") if ";" in env_keys else env_keys.split(",")
    parts = [p.strip() for p in parts if p.strip()]
    if parts:
        key = parts[0]

if not key:
    print("  ❌ Could not find any key in api_keys.txt or GEMINI_API_KEYS.")
    print("     Run this script from the backend folder that contains api_keys.txt.")
else:
    masked = f"{key[:6]}...{key[-4:]} (length {len(key)})"
    print(f"  Testing key: {masked}")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
    body = json.dumps({
        "contents": [{"parts": [{"text": "Say OK"}]}]
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            print(f"  ✅ SUCCESS — status {resp.status}")
            print("  → The key itself is VALID. The problem is in how the")
            print("    google-genai SDK/client is configured in your app")
            print("    (likely Vertex-mode auto-switch or client init).")
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        print(f"  ❌ FAILED — HTTP {e.code}")
        print(f"  Response: {error_body[:800]}")
        if e.code == 401 or e.code == 403:
            print("\n  → The key itself is invalid, revoked, restricted, or the")
            print("    Generative Language API isn't enabled for its project.")
            print("    This confirms it's a KEY problem, not an SDK/env problem.")
    except Exception as e:
        print(f"  ❌ Request failed: {e}")

print()
print("Done. Paste the full output back to Claude for the next step.")