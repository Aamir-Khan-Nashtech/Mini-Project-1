from pydantic import BaseModel


class UploadResponse(BaseModel):
    original_filename: str
    stored_path: str
    extracted_path: str
    embedding_path: str


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str


class SearchResult(BaseModel):
    row_data: dict
    score: float
    source_file: str


class SearchResponse(BaseModel):
    results: list[SearchResult]
    total_matches: int
    query: str
