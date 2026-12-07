"""Metadata schemas for visual embeddings."""

from datetime import datetime

from pydantic import BaseModel, Field


class EmbeddingMetadata(BaseModel):
    """Metadata describing an extracted visual embedding."""

    asset_id: str = Field(min_length=64, max_length=64)
    filename: str
    file_path: str

    model_name: str
    embedding_dim: int = Field(gt=0)
    normalized: bool

    vector_index: int = Field(ge=0)
    extracted_at: datetime
