"""Typed project configuration, loaded from ``config/settings.yaml`` via pydantic-settings.

Nothing in the codebase should hardcode a tunable number: add a field here and a line to
``config/settings.yaml`` instead. Everything random is seeded from :attr:`Settings.seed`, so the
same config reproduces the same population, the same corruption, and the same metrics.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class PopulationConfig(BaseModel):
    """Size and shape of the true underlying population."""

    n_entities: int = 1200
    max_duplicates: int = 4
    duplicate_rate: float = 0.62


class CorruptionConfig(BaseModel):
    """Per-record probability of each realistic corruption."""

    typo_rate: float = 0.35
    nickname_rate: float = 0.28
    maiden_name_rate: float = 0.10
    reorder_rate: float = 0.14
    abbreviation_rate: float = 0.30
    formatting_rate: float = 0.45
    missing_field_rate: float = 0.14
    alt_email_rate: float = 0.30


class BlockingConfig(BaseModel):
    """Which blocking keys to union (multi-pass) and the sorted-neighbourhood window."""

    strategies: list[str] = Field(
        default_factory=lambda: ["soundex_last_postcode", "email_local", "first_last_initial"]
    )
    sorted_neighbourhood_window: int = 5


class PairScoreConfig(BaseModel):
    """Match thresholds and the rule-based field weights."""

    match_threshold: float = 0.70
    possible_threshold: float = 0.55
    field_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "first_name": 1.0,
            "last_name": 1.0,
            "email": 1.4,
            "phone": 1.2,
            "street": 0.9,
            "city": 0.5,
            "postcode": 0.8,
            "dob": 1.0,
        }
    )


class AllPairsConfig(BaseModel):
    """Cap on the quadratic all-pairs baseline so it stays runnable on two cores."""

    sample_records: int = 3000


class PathsConfig(BaseModel):
    """Where generated data and notebook artifacts are written (relative to the project root)."""

    data_dir: Path = Path("data")
    figures_dir: Path = Path("outputs/figures")
    tables_dir: Path = Path("outputs/tables")


class Settings(BaseSettings):
    """Top-level configuration for the whole arena."""

    model_config = SettingsConfigDict(
        yaml_file=CONFIG_PATH,
        env_prefix="ERA_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    seed: int = 42
    population: PopulationConfig = Field(default_factory=PopulationConfig)
    corruption: CorruptionConfig = Field(default_factory=CorruptionConfig)
    blocking: BlockingConfig = Field(default_factory=BlockingConfig)
    pair_score: PairScoreConfig = Field(default_factory=PairScoreConfig)
    all_pairs: AllPairsConfig = Field(default_factory=AllPairsConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    def resolved_paths(self) -> PathsConfig:
        """Return the paths made absolute against the project root."""
        return PathsConfig(
            data_dir=PROJECT_ROOT / self.paths.data_dir,
            figures_dir=PROJECT_ROOT / self.paths.figures_dir,
            tables_dir=PROJECT_ROOT / self.paths.tables_dir,
        )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Precedence: explicit constructor args, then settings.yaml, then environment.
        return (init_settings, YamlConfigSettingsSource(settings_cls), env_settings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached project settings read from ``config/settings.yaml``."""
    return Settings()
