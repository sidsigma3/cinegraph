"""Single place where environment turns into typed settings.

Everything reads from .env with override=True so a shell variable left over
from another project can't silently point CineGraph at CareerPilot's data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# override=True: the .env file wins over anything already exported in the shell.
load_dotenv(PROJECT_ROOT / ".env", override=True)


class ConfigError(RuntimeError):
    """Raised when a required setting is missing, with a fix-it hint."""


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value or value.startswith("<"):
        raise ConfigError(
            f"{name} is not set in {PROJECT_ROOT / '.env'}. "
            f"Copy .env.example to .env and fill it in."
        )
    return value


@dataclass(frozen=True)
class Settings:
    database_url: str
    pg_schema: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neo4j_database: str
    google_api_key: str
    model: str
    embed_model: str
    embed_dims: int
    data_dir: Path
    memory_enabled: bool
    tracing_enabled: bool
    enrich_enabled: bool

    # --- lazy accessors: only validate what a given command actually needs ---

    @property
    def has_google(self) -> bool:
        return bool(self.google_api_key)


def load_settings() -> Settings:
    data_dir = Path(os.getenv("DATA_DIR", "ml-latest-small"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    return Settings(
        database_url=os.getenv("DATABASE_URL", ""),
        pg_schema=os.getenv("PG_SCHEMA", "cinegraph"),
        neo4j_uri=os.getenv("NEO4J_URI", ""),
        neo4j_user=os.getenv("NEO4J_USERNAME", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
        google_api_key=os.getenv("GOOGLE_API_KEY", ""),
        # NOT gemini-2.0-flash: it was retired mid-project and still appears in
        # ListModels while 404-ing on generateContent. A stale default is a trap
        # that only springs when .env is missing — exactly when you can least
        # afford a confusing error.
        model=os.getenv("MODEL", "gemini-3.6-flash"),
        embed_model=os.getenv("EMBED_MODEL", "models/gemini-embedding-001"),
        embed_dims=int(os.getenv("EMBED_DIMS", "768")),
        data_dir=data_dir,
        memory_enabled=os.getenv("MEMORY_ENABLED", "true").lower() in {"1", "true", "yes"},
        tracing_enabled=os.getenv("TRACING_ENABLED", "true").lower() in {"1", "true", "yes"},
        enrich_enabled=os.getenv("ENRICH_ENABLED", "false").lower() in {"1", "true", "yes"},
    )


settings = load_settings()


# LangSmith reads these straight from the environment — importing this module
# is enough to turn tracing on, because load_dotenv() above has already put
# them there. Nothing else in the codebase needs to know about it.
#
#   LANGSMITH_TRACING=true
#   LANGSMITH_API_KEY=lsv2_...
#   LANGSMITH_PROJECT=cinegraph
def langsmith_status() -> str:
    if os.getenv("LANGSMITH_TRACING", "").lower() not in {"true", "1"}:
        return "off — set LANGSMITH_TRACING=true in .env"
    if not os.getenv("LANGSMITH_API_KEY"):
        return "enabled but LANGSMITH_API_KEY is missing"
    return f"on — project {os.getenv('LANGSMITH_PROJECT', 'default')!r}"


def require_postgres() -> str:
    return _require("DATABASE_URL")


def require_neo4j() -> tuple[str, str, str]:
    return _require("NEO4J_URI"), _require("NEO4J_USERNAME"), _require("NEO4J_PASSWORD")


def require_google() -> str:
    return _require("GOOGLE_API_KEY")
