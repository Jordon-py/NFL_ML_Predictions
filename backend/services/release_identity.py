"""Public allowlisted release provenance, sourced from the running Heroku slug."""
import os
import re

from fastapi.responses import JSONResponse


from backend.release_manifest import RELEASE_ID

def get_release_identity() -> JSONResponse:
    sha = os.getenv("HEROKU_SLUG_COMMIT", "")
    version = os.getenv("HEROKU_RELEASE_VERSION", "")
    return JSONResponse(
        {
            "release_id": RELEASE_ID,
            "git_sha": sha.lower() if re.fullmatch(r"[0-9a-fA-F]{40}", sha) else None,
            "release_version": version if re.fullmatch(r"v[1-9][0-9]*", version) else None,
            "source": "embedded_release_manifest",
        },
        headers={"Cache-Control": "no-store"},
    )
