"""Streamlit 聊天界面。

启动：streamlit run app/ui.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.embeddings import EmbeddingClient
from app.generator import LLMClient
from app.pipeline import RAGPipeline
from app.settings import load_settings
from app.vector_store import VectorStore

st.set_page_config(page_title='CourseRAG 课程资料问答', page_icon='📚', layout='wide')
st.title('📚 CourseRAG 课程资料问答')
st.caption('混合检索（BM25+向量）· 来源引用 · 低相关拒答 · 多轮问题改写')


@st.cache_resource(show_spinner='加载知识库...')
def load_pipeline():
    settings = load_settings()
    if not VectorStore.exists(settings.index_path):
        return None, settings
    embeddings = EmbeddingClient(settings.embedding.model, settings.llm.api_key,
                                 settings.llm.base_url, settings.embedding.batch_size)
    llm = LLMClient(settings.llm.model, settings.llm.api_key, settings.llm.base_url,
                    settings.llm.temperature, settings.llm.max_tokens)
    return RAGPipeline.from_index(settings, embeddings, llm), settings


try:
    pipeline, settings = load_pipeline()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if pipeline is None:
    st.warning('知识库尚未构建。请先运行：python scripts/ingest.py --docs data/sample_docs')
    st.stop()

with st.sidebar:
    st.subheader('当前配置')
    st.write(f"LLM：{settings.llm.model}")
    st.write(f"Embedding：{settings.embedding.model}")
    st.write(f"重排：{'开启' if settings.rerank.enabled else '关闭'}")
    st.write(f"知识块数：{len(pipeline.vector_store.chunks)}")
    if st.button('清空对话'):
        st.session_state.messages = []

if 'messages' not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        if message.get('sources'):
            with st.expander('参考来源'):
                for source in message['sources']:
                    st.markdown(f"**[{source['index']}] {source['course']}·{source['chapter']}**（{source['source']}）")
                    st.caption(source['snippet'])

question = st.chat_input('请输入课程相关问题，例如：常见的页面置换算法有哪些？')
if question:
    st.session_state.messages.append({'role': 'user', 'content': question})
    with st.chat_message('user'):
        st.markdown(question)
    history = [{'role': m['role'], 'content': m['content']}
               for m in st.session_state.messages[:-1]][-6:]
    with st.chat_message('assistant'):
        with st.spinner('检索并生成中...'):
            result = pipeline.answer(question, history)
        st.markdown(result.answer)
        if result.sources:
            with st.expander('参考来源'):
                for source in result.sources:
                    st.markdown(f"**[{source['index']}] {source['course']}·{source['chapter']}**（{source['source']}）")
                    st.caption(source['snippet'])
    st.session_state.messages.append({'role': 'assistant', 'content': result.answer,
                                      'sources': result.sources})
