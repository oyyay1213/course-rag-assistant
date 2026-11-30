import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import load_chunks


@pytest.fixture(scope='session')
def sample_docs_dir() -> Path:
    return PROJECT_ROOT / 'data' / 'sample_docs'


@pytest.fixture(scope='session')
def sample_chunks(sample_docs_dir):
    return load_chunks(sample_docs_dir, chunk_size=512, chunk_overlap=80)
