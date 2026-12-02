import os
from pathlib import Path
from dotenv import load_dotenv

# Load backend-specific overrides first, then fall back to root .env.
# backend/.env is gitignored and carries FRONTEND_ORIGIN and any
# backend-specific settings. The GOOGLE_API_KEY lives in root .env.
_backend_env = Path(__file__).parent / ".env"
if _backend_env.exists():
    load_dotenv(_backend_env)
else:
    load_dotenv(Path(__file__).parent.parent / ".env")

FRONTEND_ORIGINS: list[str] = [
    o.strip()
    for o in os.getenv("FRONTEND_ORIGIN", "http://localhost:5173").split(",")
    if o.strip()
]
# The portfolio edge's maxQuestionRunes matches this, so nothing it forwards
# is refused here.
MAX_QUESTION_LENGTH: int = 500
