from pydantic import BaseModel, Field


class Document(BaseModel):
    doc_id: str
    text: str


class RankedDoc(BaseModel):
    doc_id: str
    text: str
    score: float
    rank: int = Field(ge=1)
    previous_rank: int | None = None


