"""Environment-driven configuration for paths, inference endpoints and storage.

Every value here has a working default, so the repository runs out of the box
for local use. Override any of them with environment variables (a `.env` file
at the repository root is loaded automatically) when running against your own
cluster, bucket or inference server.

    THESIS_DATA_ROOT      where datasets live            (default: <repo>/data)
    THESIS_BASE_URL       OpenAI-compatible endpoint     (default: http://localhost:8000/v1)
    THESIS_API_KEY        key for that endpoint          (default: not-needed)
    THESIS_NAMESPACE      model namespace prefix, if any (default: empty)
    THESIS_MODEL_PREFIX   prefix applied to model names  (default: empty)
    THESIS_S3_BUCKET      bucket for checkpoints         (default: empty)
    PISTON_URL            Piston sandbox API             (default: http://localhost:2000/api/v2)
"""

import os
from pathlib import Path

try:  # optional, so the module works without python-dotenv installed
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


# --- paths -----------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.getenv("THESIS_DATA_ROOT", REPO_ROOT / "data"))

RAW_DIR = DATA_ROOT / "codeforces" / "raw"
PROCESSED_DIR = DATA_ROOT / "codeforces" / "processed"
SHAREGPT_DIR = DATA_ROOT / "codeforces" / "sharegpt"

CODEFORCES_RESULTS = REPO_ROOT / "codeforces_results"
CRUXEVAL_RESULTS = REPO_ROOT / "cruxeval_results"
ANALYSIS_OUTPUTS = REPO_ROOT / "analysis_outputs"
PROMPTS_DIR = REPO_ROOT / "prompts"
CONFIGS_DIR = REPO_ROOT / "configs"


# --- inference -------------------------------------------------------------

BASE_URL = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.getenv("THESIS_API_KEY", "not-needed")

#: Namespace a served model sits in, e.g. "my-namespace". Empty for a plain
#: local server.
NAMESPACE = os.getenv("THESIS_NAMESPACE", "")

#: Prefix applied to served model names. The original cluster deployment
#: prefixed every model with a user tag; a local server usually needs none.
MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")


def served_model_name(name: str) -> str:
    """Full model identifier to send to the inference endpoint.

    Combines the optional namespace and prefix, so ``"qwen25-coder-7b"``
    becomes ``"<namespace>/<prefix><name>"`` when those are configured and
    plain ``"qwen25-coder-7b"`` when they are not.
    """
    full = f"{MODEL_PREFIX}{name}"
    return f"{NAMESPACE}/{full}" if NAMESPACE else full


# --- storage ---------------------------------------------------------------

#: Bucket holding model checkpoints, e.g. "s3://my-bucket/experiments".
#: Empty means checkpoints are read from and written to local paths.
S3_BUCKET = os.getenv("THESIS_S3_BUCKET", "")


def s3_path(*parts: str) -> str:
    """Join ``parts`` onto :data:`S3_BUCKET`, or return a local path if unset."""
    tail = "/".join(p.strip("/") for p in parts if p)
    if not S3_BUCKET:
        return str(REPO_ROOT / "checkpoints" / tail)
    return f"{S3_BUCKET.rstrip('/')}/{tail}"


# --- sandbox ---------------------------------------------------------------

PISTON_URL = os.getenv("PISTON_URL", "http://localhost:2000/api/v2")
