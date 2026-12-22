"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    """Database and application configuration."""

    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "visual_asset_intelligence"
    db_user: str = "vai_user"
    db_password: SecretStr

    model_config = SettingsConfigDict(
        env_prefix="VAI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def database_url(self) -> URL:
        """Construct a PostgreSQL connection URL."""

        return URL.create(
            drivername="postgresql+psycopg",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )

    iaqa_enabled: bool = False
    iaqa_device: str = "cpu"
    iaqa_threads: int = 4
    iaqa_default_model: Literal["teacher", "student"] = "teacher"
    iaqa_student_enabled: bool = False
    iaqa_student_checkpoint: Path = Path("weights/iaqa/student/deploy_hybrid_snn.pt")
    iaqa_student_sha256: str | None = None

    iaqa_checkpoint: Path = Path(
        "weights/iaqa/vit_small_patch14_dinov2_multicol_best.pt"
    )

    scene_checkpoint: Path = Path("weights/scene/best.pt")


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()
