"""多轮对话问题改写：把指代性追问改写为独立问题。"""
from __future__ import annotations

REWRITE_PROMPT = (
    '根据以下对话历史，把用户的最新问题改写为一个不依赖上下文、可独立检索的问题。'
    '只输出改写后的问题本身，不要解释。若最新问题已经独立完整，原样输出。'
)


def condense_question(llm, history: list[dict], question: str, max_turns: int = 3) -> str:
    """history 形如 [{'role': 'user'|'assistant', 'content': str}, ...]。"""
    if not history:
        return question
    recent = history[-max_turns * 2:]
    dialogue = '\n'.join(
        f"{'用户' if turn['role'] == 'user' else '助手'}：{turn['content']}"
        for turn in recent
    )
    messages = [
        {'role': 'system', 'content': REWRITE_PROMPT},
        {'role': 'user', 'content': f'对话历史：\n{dialogue}\n\n最新问题：{question}'},
    ]
    try:
        rewritten = llm.chat(messages).strip()
        return rewritten or question
    except Exception:
        # 改写失败不阻塞问答主流程
        return question
