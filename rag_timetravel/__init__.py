"""rag-timetravel: event-sourced RAG pipeline with time-travel debugging."""

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import QueryResult, RAGPipeline
from rag_timetravel.diff.comparator import Comparator, DiffReport
from rag_timetravel.replay.engine import ReplayEngine, ReplayResult

__version__ = "0.1.0"
__all__ = [
    "PipelineConfig",
    "RAGPipeline",
    "QueryResult",
    "ReplayEngine",
    "ReplayResult",
    "Comparator",
    "DiffReport",
]
