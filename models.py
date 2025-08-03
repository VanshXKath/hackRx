from pydantic import BaseModel, Field, validator, ConfigDict
from typing import List, Dict, Optional, Any
from datetime import datetime

class HackRxRequest(BaseModel):
    documents: str = Field(..., description="Document URL to process")
    questions: List[str] = Field(..., min_items=1, description="List of questions")

class HackRxResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    answers: List[str] = Field(..., description="Generated answers")
    processing_time: Optional[float] = None
    model_used: Optional[str] = None
    cache_hit: Optional[bool] = None
    accuracy_score: Optional[float] = None  # NEW!
    answer_accuracies: Optional[List[float]] = None  # NEW!
    quality_check: Optional[Dict[str, Any]] = None  # NEW!

class DocumentMetadata(BaseModel):
    page_count: Optional[int] = None
    title: Optional[str] = None
    subject: Optional[str] = None
    extraction_method: Optional[str] = None
    char_count: int
    word_count: int
    processing_time: float

class DocumentSection(BaseModel):
    section_id: int
    text: str
    sentence_count: int
    char_count: int
    word_count: int
    first_sentence: str
    keywords: List[str]

class ProcessedDocument(BaseModel):
    success: bool
    document_type: Optional[str] = None
    full_text: Optional[str] = None
    sections: Optional[List[DocumentSection]] = None
    metadata: Optional[DocumentMetadata] = None
    doc_hash: Optional[str] = None
    processing_time: Optional[float] = None
    total_chars: Optional[int] = None
    total_words: Optional[int] = None
    url: str
    error: Optional[str] = None
    
    @validator('sections', pre=True)
    def convert_sections(cls, v):
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return [DocumentSection(**section) for section in v]
        return v

class PerformanceStats(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    model: str
    calls: int
    avg_response_time: float
    error_rate: float
    total_time: float

class SystemHealth(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    status: str
    uptime: float
    cache_stats: Dict[str, Any]
    model_stats: Dict[str, Any]
    memory_usage: Dict[str, float]
    timestamp: datetime = Field(default_factory=datetime.now)

class AccuracyMetrics(BaseModel):
    """Model for tracking answer accuracy"""
    overall_accuracy: float
    individual_accuracies: List[float]
    quality_metrics: Dict[str, Any]
    meets_threshold: bool
    threshold: float = 70.0
