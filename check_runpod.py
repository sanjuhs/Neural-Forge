"""Check pod-list access without printing identifiers or launching compute."""
import json
import os
import sys
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def check():
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        return "Missing RUNPOD_API_KEY in this process."
    req = Request("https://api.runpod.io/v2/pods", method="GET")
    req.add_unredirected_header("Authorization", "Bearer " + key)
    try:
        with urlopen(req, timeout=15) as response:
            data = json.load(response)
            pods = data if isinstance(data, list) else data.get("pods")
            if not isinstance(pods, list):
                return "Pod count unavailable. Unexpected response."
            print(f"HTTP {response.status}. Visible pods: {len(pods)}.")
    except HTTPError as exc:
        return f"HTTP {exc.code}. Pod count unavailable."
    except (OSError, ValueError, AttributeError):
        return "Pod list unavailable."


if __name__ == "__main__":
    sys.exit(check())
