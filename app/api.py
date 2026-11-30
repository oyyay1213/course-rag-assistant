"""FastAPI 服务：健康检查、文档上传、知识库问答。

启动：uvicorn app.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .embeddings import EmbeddingClient
from .generator import LLMClient
from .indexing import build_index
from .ingestion import SUPPORTED_SUFFIXES
from .pipeline import RAGPipeline
from .schemas import AskRequest, AskResponse, HealthResponse, UploadResponse
from .settings import load_settings
from .vector_store import VectorStore

app = FastAPI(title='CourseRAG API', version='0.1.0',
              description='课程资料RAG智能问答系统（基于Langchain-Chatchat架构思想的独立实现）')

settings = load_settings()
_pipeline: RAGPipeline | None = None


def _embedding_client() -> EmbeddingClient:
    return EmbeddingClient(settings.embedding.model, settings.llm.api_key,
                           settings.llm.base_url, settings.embedding.batch_size)


def _llm_client() -> LLMClient:
    return LLMClient(settings.llm.model, settings.llm.api_key, settings.llm.base_url,
                     settings.llm.temperature, settings.llm.max_tokens)


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        if not VectorStore.exists(settings.index_path):
            raise HTTPException(status_code=503, detail='知识库尚未构建，请先运行 python scripts/ingest.py --docs data/sample_docs')
        try:
            _pipeline = RAGPipeline.from_index(settings, _embedding_client(), _llm_client())
        except ValueError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _pipeline


@app.get('/health', response_model=HealthResponse)
def health() -> HealthResponse:
    ready = VectorStore.exists(settings.index_path)
    count = 0
    if ready:
        count = len(VectorStore.load(settings.index_path).chunks)
    return HealthResponse(status='ok', index_ready=ready, chunk_count=count)


@app.post('/kb/upload', response_model=UploadResponse)
async def upload(file: UploadFile = File(...), course: str = Form('未分类')) -> UploadResponse:
    suffix = Path(file.filename or '').suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f'仅支持 {sorted(SUPPORTED_SUFFIXES)} 格式')
    target_dir = settings.knowledge_path / course
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(file.filename).name
    target.write_bytes(await file.read())
    try:
        stats = build_index(settings.knowledge_path, settings, _embedding_client())
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    global _pipeline
    _pipeline = None
    return UploadResponse(filename=target.name, course=course,
                          chunk_count=stats['chunk_count'], message='上传成功，知识库已重建')


@app.post('/ask', response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail='问题不能为空')
    pipeline = get_pipeline()
    result = pipeline.answer(request.question, [turn.model_dump() for turn in request.history])
    return AskResponse(answer=result.answer, standalone_question=result.standalone_question,
                       refused=result.refused, sources=result.sources)
