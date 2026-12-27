import os
from pathlib import Path
BASE = Path(__file__).resolve().parent.parent

def get_config(overrides=None):
    cfg = {
        "DATABASE_URL": os.getenv("DATABASE_URL", f"sqlite:///{(BASE/'data'/'opspilot.db').as_posix()}"),
        "ARTIFACT_DIR": os.getenv("ARTIFACT_DIR", str(BASE/"ml"/"artifacts")),
        "DOCS_DIR": os.getenv("DOCS_DIR", str(BASE/"documents"/"sample_policies")),
        "KNOWLEDGE_FILE": os.getenv("KNOWLEDGE_FILE", str(BASE/"documents"/"knowledge"/"chunks.json")),
        "AUTH_USER": os.getenv("OPSPILOT_USER", ""),
        "AUTH_PASSWORD": os.getenv("OPSPILOT_PASSWORD", ""),
        "LLM_API_KEY": os.getenv("LLM_API_KEY", ""),
        "LLM_BASE_URL": os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        "LLM_MODEL": os.getenv("LLM_MODEL", "gpt-4o-mini"),
    }
    cfg.update(overrides or {})
    return cfg
