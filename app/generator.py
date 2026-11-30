"""LLM 客户端与回答生成：OpenAI 兼容 Chat API，带来源引用约束。"""
from __future__ import annotations

from .fusion import FusedHit

SYSTEM_PROMPT = (
    '你是课程资料问答助手。请严格遵守以下规则：\n'
    '1. 只依据提供的资料回答，禁止编造资料之外的内容；\n'
    '2. 引用资料时在对应句子末尾用[编号]标注来源，例如[1]或[2][3]；\n'
    '3. 资料不足以回答时，明确说明“根据现有课程资料无法回答该问题”；\n'
    '4. 回答使用简体中文，条理清晰，必要时分点。'
)


class LLMClient:
    def __init__(self, model: str, api_key: str, base_url: str,
                 temperature: float = 0.2, max_tokens: int = 1024):
        from openai import OpenAI
        if not api_key:
            raise ValueError('缺少 OPENAI_API_KEY，无法调用大模型接口。')
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(self, messages: list[dict]) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ''


def build_context(hits: list[FusedHit]) -> str:
    blocks = []
    for index, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        blocks.append(f'[{index}]（{chunk.course}·{chunk.chapter}）\n{chunk.text}')
    return '\n\n'.join(blocks)


def generate_answer(llm: LLMClient, question: str, hits: list[FusedHit]) -> str:
    context = build_context(hits)
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': f'课程资料：\n{context}\n\n问题：{question}'},
    ]
    return llm.chat(messages)
