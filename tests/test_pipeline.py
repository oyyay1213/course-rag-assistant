from app.embeddings import HashingEmbeddings
from app.pipeline import REFUSAL_ANSWER, RAGPipeline
from app.settings import Settings
from app.vector_store import VectorStore


class FakeLLM:
    """离线替身：改写请求返回独立问题，生成请求返回带引用的固定答案。"""

    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        system = messages[0]['content']
        if system.startswith('根据以下对话历史'):
            return 'LRU算法的基本思想是什么？'
        return 'LRU淘汰最近最长时间未被访问的页面[1]。'


def build_pipeline(sample_chunks) -> RAGPipeline:
    settings = Settings()
    embeddings = HashingEmbeddings()
    vectors = embeddings.embed([chunk.text for chunk in sample_chunks])
    store = VectorStore(sample_chunks, vectors)
    return RAGPipeline(settings, embeddings, FakeLLM(), vector_store=store)


def test_relevant_question_answered_with_sources(sample_chunks):
    pipeline = build_pipeline(sample_chunks)
    result = pipeline.answer('常见的页面置换算法有哪些？')
    assert not result.refused
    assert '[1]' in result.answer
    assert result.sources
    assert result.sources[0]['course'] == '操作系统'
    assert result.sources[0]['index'] == 1


def test_irrelevant_question_refused(sample_chunks):
    pipeline = build_pipeline(sample_chunks)
    result = pipeline.answer('今晚世界杯决赛比分预测')
    assert result.refused
    assert result.answer == REFUSAL_ANSWER
    assert result.sources == []


def test_history_triggers_rewrite(sample_chunks):
    pipeline = build_pipeline(sample_chunks)
    history = [
        {'role': 'user', 'content': '常见的页面置换算法有哪些？'},
        {'role': 'assistant', 'content': '有OPT、FIFO、LRU、CLOCK。'},
    ]
    result = pipeline.answer('它的思想是什么？', history)
    assert result.standalone_question == 'LRU算法的基本思想是什么？'
    assert not result.refused


def test_rewrite_failure_falls_back(sample_chunks):
    pipeline = build_pipeline(sample_chunks)

    class BrokenLLM(FakeLLM):
        def chat(self, messages):
            if messages[0]['content'].startswith('根据以下对话历史'):
                raise RuntimeError('mock network error')
            return '回答[1]'

    pipeline.llm = BrokenLLM()
    history = [{'role': 'user', 'content': '介绍一下LRU'}]
    result = pipeline.answer('它和FIFO有什么区别？', history)
    assert result.standalone_question == '它和FIFO有什么区别？'
