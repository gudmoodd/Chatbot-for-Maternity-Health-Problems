import re
import requests

from .prompt import SYSTEM_PROMPT, build_prompt


def clean_answer(text: str) -> str:
    text = text or ""

    # Remove copied RAG technical metadata.
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        lower = stripped.lower()

        if lower.startswith("nguồn:") and (
            "score:" in lower
            or "đoạn:" in lower
            or "tiêu đề:" in lower
            or "url" in lower
        ):
            continue

        if " | score:" in lower or " | đoạn:" in lower:
            continue

        if lower.startswith("score:") or lower.startswith("url:"):
            continue

        if lower.startswith("đoạn:") or lower.startswith("chunk"):
            continue

        lines.append(line)

    text = "\n".join(lines)

    # Replace common English phrases that may leak from retrieved documents/model output.
    replacements = {
        "preterm birth": "sinh non",
        "preterm labor": "chuyển dạ sinh non",
        "vaginal bleeding": "ra máu âm đạo",
        "pelvic pressure": "cảm giác nặng tức vùng chậu",
        "contractions": "cơn co tử cung",
        "discharge": "dịch tiết âm đạo",
        "fetal movement": "thai máy",
        "preeclampsia": "tiền sản giật",
        "postpartum": "sau sinh",
        "pregnancy": "thai kỳ",
    }

    for en, vi in replacements.items():
        text = re.sub(en, vi, text, flags=re.IGNORECASE)

    # Clean repeated blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return text


class QwenAdapterLLM:
    def __init__(self):
        self.loaded = False

    def load(self):
        # GGUF model is served externally by llama-server.
        self.loaded = True
        return None

    def mock_answer(self, user_message: str, sources_text: str) -> str:
        return f"""
Đây là câu trả lời demo vì MOCK_LLM=true. Câu hỏi của bạn là: {user_message}

Khi chạy model thật, câu trả lời sẽ được tạo dựa trên RAG và các quy tắc an toàn thai sản, nhưng không ép thành các mục cố định.
""".strip()

    def generate(
        self,
        user_message: str,
        rag_context: str,
        safety_note: str,
        sources_text: str,
        history: list[dict],
    ) -> str:
        from .settings import get_settings

        settings = get_settings()

        if settings.MOCK_LLM:
            return self.mock_answer(user_message, sources_text)

        self.load()

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        keep = max(0, int(settings.MAX_HISTORY_MESSAGES))

        if keep > 0:
            recent_history = history[-keep:]
        else:
            recent_history = []

        for m in recent_history:
            role = m.get("role")
            content = (m.get("content") or "")[:600]
            if role in ["user", "assistant"] and content:
                messages.append({"role": role, "content": content})

        messages.append(
            {
                "role": "user",
                "content": build_prompt(user_message, rag_context, safety_note),
            }
        )

        payload = {
            "messages": messages,
            "max_tokens": int(settings.MAX_NEW_TOKENS),
            "temperature": float(settings.TEMPERATURE),
            "top_p": float(settings.TOP_P),
            "stop": ["<|im_end|>", "<|endoftext|>"],
        }   

        response = requests.post(
            settings.LLAMA_SERVER_URL,
            json=payload,
            timeout=300,
        )

        if response.status_code >= 400:
            raise RuntimeError(
                f"llama-server error {response.status_code}: {response.text[:1000]}"
            )

        data = response.json()
        answer = data["choices"][0]["message"]["content"]

        return clean_answer(answer)


llm = QwenAdapterLLM()