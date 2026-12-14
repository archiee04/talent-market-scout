"""Central configuration: env vars and tunable thresholds in one place.

Every magic number the agent's decisions depend on lives here, so the
routing behaviour can be explained (and changed) without reading node code.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _secret(name: str) -> str:
    """Env value with stray whitespace/quotes removed (common when pasting into a dashboard)."""
    return os.getenv(name, "").strip().strip("\"'").strip()


# --- Secrets / providers -----------------------------------------------------
GEMINI_API_KEY = _secret("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

ADZUNA_APP_ID = _secret("ADZUNA_APP_ID")
ADZUNA_APP_KEY = _secret("ADZUNA_APP_KEY")
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

# --- Routing decisions ---------------------------------------------------------
# Decision 1: "Request clear?" - how many times we may pause to ask before we
# stop asking and proceed with stated assumptions (handles vague answers).
MAX_CLARIFY_ROUNDS = 2

# Decision 2: "Enough postings?" - minimum relevant, de-duplicated postings
# before we analyse. Below this we broaden; at most MAX_BROADEN_RETRIES times.
MIN_POSTINGS = 30
MAX_BROADEN_RETRIES = 2

# --- Fetching --------------------------------------------------------------------
RESULTS_PER_PAGE = 50          # Adzuna maximum
MAX_PAGES_PER_CALL = 5         # cap per tool call (250 postings)
MAX_TOOL_CALLS_PER_FETCH = 6   # protects the free-tier rate limit
DEFAULT_TARGET_POSTINGS = 150
MAX_TARGET_POSTINGS = 400
HTTP_TIMEOUT_SECONDS = 20
HTTP_MAX_ATTEMPTS = 4          # retries on 429 / 5xx / timeouts with backoff

# --- Analysis ----------------------------------------------------------------------
BATCH_SIZE = 50                # postings per LLM batch (fan-out with Send)

# Confidence thresholds = number of postings behind an insight.
# 30+ is the usual "large enough to trust a median/share" rule of thumb;
# below 10 a single employer can swing the result.
CONFIDENCE_HIGH_MIN = 30
CONFIDENCE_MEDIUM_MIN = 10
