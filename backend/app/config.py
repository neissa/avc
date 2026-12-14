from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NeuroHemo AI"
    app_version: str = "1.0.0"
    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'storage' / 'neurohemo.db').as_posix()}"
    storage_dir: str = str(BACKEND_ROOT / "storage")
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # AI local inference engine ("auto" | "pytorch" | "radiological")
    ai_engine_mode: str = "auto"
    ai_model_weights: str = ""

    # LLM Clinical Synthesis ("auto" | "gemini" | "openai" | "ollama" | "local_template")
    llm_provider: str = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    @property
    def storage_path(self) -> Path:
        path = Path(self.storage_dir)
        if not path.is_absolute():
            path = (BACKEND_ROOT / path).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_database_url(self) -> str:
        url = self.database_url
        if url.startswith("sqlite:///"):
            raw = url.replace("sqlite:///", "", 1)
            p = Path(raw)
            if not p.is_absolute():
                p = (BACKEND_ROOT / p).resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{p.as_posix()}"
        return url

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
