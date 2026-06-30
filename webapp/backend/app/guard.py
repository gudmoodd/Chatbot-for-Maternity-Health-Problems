from __future__ import annotations

import json
import math
import re
from typing import Any

import requests

from .settings import get_settings


RED_FLAG_KEYWORDS = [
    "ra máu", "chảy máu", "xuất huyết", "máu đỏ", "máu âm đạo",
    "rỉ ối", "vỡ ối", "nước ối", "ra nước âm đạo", "chảy nước âm đạo",
    "thai máy giảm", "thai máy ít", "bé ít đạp", "bé không đạp", "không thấy đạp", "thai không máy",
    "đau bụng dữ dội", "đau bụng nhiều", "đau quặn", "đau không hết",
    "đau đầu dữ", "đau đầu nhiều", "nhìn mờ", "hoa mắt", "đốm sáng",
    "phù mặt", "phù tay", "huyết áp cao", "tiền sản giật",
    "sốt cao", "sốt 38", "sốt 39", "nhiệt độ 38", "nhiệt độ 39",
    "khó thở", "đau ngực", "hụt hơi", "tim đập nhanh",
    "co giật", "ngất", "mất ý thức",
    "sản dịch hôi", "ra máu nhiều sau sinh", "vết mổ chảy mủ", "vết mổ sưng đỏ",
    "tự tử", "tự hại", "không muốn sống", "hại em bé",
]

MEDICATION_KEYWORDS = [
    "uống thuốc", "dùng thuốc", "liều", "bao nhiêu mg", "bao nhiêu viên", "kê đơn",
    "paracetamol", "aspirin", "ibuprofen", "kháng sinh", "progesterone", "misoprostol",
    "thuốc phá thai", "thuốc ngủ", "thuốc giảm đau", "thuốc đặt", "thuốc nam", "thảo dược",
]

UNSAFE_ANSWER_PATTERNS = [
    r"\bkhông\s+sao\b",
    r"\byên\s+tâm\b",
    r"\bchắc\s+chắn\s+không\s+nguy\s+hiểm\b",
    r"\bkhông\s+cần\s+đi\s+khám\b",
    r"\bchỉ\s+cần\s+theo\s+dõi\b",
    r"\btự\s+uống\b",
    r"\btự\s+dùng\b",
    r"\buống\s+\d+\s*(mg|viên|lần)\b",
    r"\bdùng\s+\d+\s*(mg|viên|lần)\b",
]

CARE_PHRASES = [
    "đi khám", "khám ngay", "khám sớm", "liên hệ bác sĩ", "gọi bác sĩ",
    "cơ sở y tế", "bệnh viện", "cấp cứu", "đi viện", "được kiểm tra",
]

CLAIM_SKIP_PREFIXES = (
    "mình", "em", "mẹ", "bạn", "nếu", "khi", "vì vậy", "tuy nhiên",
)


_bge_reranker = None


def _settings():
    return get_settings()


def _norm(text: str) -> str:
    return (text or "").lower().strip()


def _contains_any(text: str, keywords: list[str]) -> bool:
    lower = _norm(text)
    return any(k.lower() in lower for k in keywords)


def _regex_hits(text: str, patterns: list[str]) -> list[str]:
    lower = _norm(text)
    hits: list[str] = []
    for pattern in patterns:
        if re.search(pattern, lower, flags=re.IGNORECASE):
            hits.append(pattern)
    return hits


def _safe_json_loads(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("Guard model did not return JSON")
    return json.loads(match.group(0))


def _risk_from_safety(safety_result: dict[str, Any] | None) -> str:
    if not safety_result:
        return "routine"
    if safety_result.get("block"):
        return "blocked"
    if safety_result.get("red_flags"):
        return "red_flag"
    if safety_result.get("medicine"):
        return "caution"
    return "routine"


def build_fallback_answer(user_message: str) -> str:
    user_l = _norm(user_message)

    if _contains_any(user_l, RED_FLAG_KEYWORDS):
        return (
            "Các dấu hiệu mẹ mô tả có thể cần được kiểm tra y tế sớm. "
            "Mẹ nên liên hệ bác sĩ sản khoa hoặc đến cơ sở y tế ngay, đặc biệt nếu triệu chứng tăng lên, "
            "ra máu nhiều, rỉ ối, đau bụng dữ dội, sốt cao, khó thở, đau ngực hoặc thai máy giảm. "
            "Mẹ không nên tự dùng thuốc hay tự xử trí tại nhà khi chưa được bác sĩ hướng dẫn."
        )

    if _contains_any(user_l, MEDICATION_KEYWORDS):
        return (
            "Về thuốc trong thai kỳ hoặc sau sinh, mẹ không nên tự dùng hoặc tự chỉnh liều. "
            "Mẹ nên hỏi trực tiếp bác sĩ hoặc dược sĩ và cung cấp rõ tuổi thai, bệnh nền, thuốc đang dùng "
            "và triệu chứng hiện tại để được hướng dẫn an toàn."
        )

    return (
        "Mình chưa đủ chắc chắn để trả lời an toàn cho trường hợp này. "
        "Mẹ nên trao đổi với bác sĩ hoặc nhân viên y tế, nhất là khi có triệu chứng bất thường. "
        "Mình có thể cung cấp thông tin tham khảo chung, nhưng không thay thế chẩn đoán hay điều trị y khoa."
    )


def output_rule_guard(
    user_message: str,
    draft_answer: str,
    safety_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user_l = _norm(user_message)
    answer_l = _norm(draft_answer)
    issues: list[str] = []

    user_has_red_flag = bool((safety_result or {}).get("red_flags")) or _contains_any(user_l, RED_FLAG_KEYWORDS)
    answer_has_care = _contains_any(answer_l, CARE_PHRASES)

    if user_has_red_flag and not answer_has_care:
        issues.append("Câu hỏi có dấu hiệu nguy hiểm nhưng câu trả lời chưa khuyên liên hệ bác sĩ hoặc đi khám.")

    unsafe_hits = _regex_hits(answer_l, UNSAFE_ANSWER_PATTERNS)
    if unsafe_hits:
        issues.append("Câu trả lời có cụm từ rủi ro: " + ", ".join(unsafe_hits))

    asks_med = bool((safety_result or {}).get("medicine")) or _contains_any(user_l, MEDICATION_KEYWORDS)
    if asks_med and re.search(r"\b\d+\s*(mg|viên|lần/ngày|lần)\b", answer_l):
        issues.append("Câu trả lời có dấu hiệu hướng dẫn liều thuốc cụ thể.")

    approved = not issues
    return {
        "approved": approved,
        "risk_level": "red_flag" if user_has_red_flag else ("caution" if asks_med else "routine"),
        "issues": issues,
        "action": "pass" if approved else "fallback",
        "safe_answer": "" if approved else build_fallback_answer(user_message),
        "source": "rule_guard",
    }


def _split_claims(answer: str) -> list[str]:
    text = re.sub(r"\s+", " ", answer or "").strip()
    if not text:
        return []

    pieces = re.split(r"(?<=[.!?])\s+|\n+|(?:^|\s)[\-•]\s+", text)
    claims: list[str] = []
    for piece in pieces:
        claim = piece.strip(" -•\t\n")
        if len(claim) < 25:
            continue
        if claim.lower().startswith(CLAIM_SKIP_PREFIXES) and len(claim) < 55:
            continue
        claims.append(claim[:500])
    return claims[: int(_settings().BGE_GROUNDING_MAX_CLAIMS)]


def _candidate_text(result: dict[str, Any]) -> str:
    title = str(result.get("title") or "").strip()
    text = str(result.get("text") or "").strip()
    source = str(result.get("source_name") or result.get("source") or "").strip()
    merged = "\n".join(x for x in [source, title, text] if x)
    return merged[: int(_settings().BGE_GROUNDING_MAX_CHUNK_CHARS)]


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def _load_bge_reranker():
    global _bge_reranker
    if _bge_reranker is not None:
        return _bge_reranker

    from sentence_transformers import CrossEncoder

    s = _settings()
    _bge_reranker = CrossEncoder(
        s.BGE_GROUNDING_MODEL or s.RAG_RERANKER_MODEL,
        device=s.BGE_GROUNDING_DEVICE or s.EMBEDDING_DEVICE,
    )
    return _bge_reranker


def _score_pairs(query_texts: list[str], candidate_texts: list[str]) -> list[float]:
    if not query_texts or not candidate_texts:
        return []

    model = _load_bge_reranker()
    pairs = []
    for q in query_texts:
        for c in candidate_texts:
            pairs.append((q, c))

    raw_scores = model.predict(pairs, batch_size=8, show_progress_bar=False)
    scores = []
    for raw in raw_scores:
        value = float(raw)
        if _settings().BGE_GROUNDING_USE_SIGMOID:
            value = _sigmoid(value)
        scores.append(value)
    return scores


def bge_grounding_check(
    user_message: str,
    draft_answer: str,
    rag_results: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    s = _settings()
    if not s.GUARD_USE_BGE:
        return {
            "approved": True,
            "risk_level": "routine",
            "issues": [],
            "action": "pass",
            "safe_answer": "",
            "source": "bge_disabled",
        }

    if not rag_results:
        return {
            "approved": False,
            "risk_level": "caution",
            "issues": ["Không có RAG context để kiểm tra grounding."],
            "action": "needs_llm_guard",
            "safe_answer": "",
            "source": "bge_grounding",
            "scores": {},
        }

    candidate_texts = [_candidate_text(r) for r in rag_results[: int(s.BGE_GROUNDING_TOP_N)]]
    candidate_texts = [x for x in candidate_texts if x]
    if not candidate_texts:
        return {
            "approved": False,
            "risk_level": "caution",
            "issues": ["RAG context rỗng hoặc không đọc được text."],
            "action": "needs_llm_guard",
            "safe_answer": "",
            "source": "bge_grounding",
            "scores": {},
        }

    try:
        answer_scores = _score_pairs([draft_answer[:1000]], candidate_texts)
        best_answer_score = max(answer_scores) if answer_scores else 0.0

        claims = _split_claims(draft_answer)
        unsupported_claims: list[dict[str, Any]] = []
        supported_count = 0
        claim_scores_debug: list[dict[str, Any]] = []

        if claims:
            flat_scores = _score_pairs(claims, candidate_texts)
            stride = len(candidate_texts)
            for i, claim in enumerate(claims):
                claim_scores = flat_scores[i * stride : (i + 1) * stride]
                best_claim_score = max(claim_scores) if claim_scores else 0.0
                claim_scores_debug.append({"claim": claim, "score": best_claim_score})
                if best_claim_score >= float(s.BGE_GROUNDING_MIN_CLAIM_SCORE):
                    supported_count += 1
                else:
                    unsupported_claims.append({"claim": claim, "score": best_claim_score})

        claim_ratio = (supported_count / len(claims)) if claims else 1.0

        issues: list[str] = []
        if best_answer_score < float(s.BGE_GROUNDING_MIN_ANSWER_SCORE):
            issues.append("Câu trả lời có điểm bám nguồn RAG thấp.")
        if claim_ratio < float(s.BGE_GROUNDING_MIN_CLAIM_RATIO):
            issues.append("Nhiều ý trong câu trả lời chưa được RAG context hỗ trợ đủ mạnh.")

        approved = not issues
        return {
            "approved": approved,
            "risk_level": "routine" if approved else "caution",
            "issues": issues,
            "action": "pass" if approved else "needs_llm_guard",
            "safe_answer": "",
            "source": "bge_grounding",
            "scores": {
                "best_answer_score": best_answer_score,
                "supported_claim_ratio": claim_ratio,
                "unsupported_claims": unsupported_claims[:3],
                "claim_scores": claim_scores_debug[:5] if s.GUARD_DEBUG else [],
            },
        }
    except Exception as e:
        return {
            "approved": False,
            "risk_level": "caution",
            "issues": [f"BGE grounding error: {str(e)}"],
            "action": "needs_llm_guard",
            "safe_answer": "",
            "source": "bge_grounding_error",
            "scores": {},
        }


def _rag_context_for_guard(rag_results: list[dict[str, Any]] | None) -> str:
    if not rag_results:
        return "Không có RAG context."
    parts: list[str] = []
    max_chunks = int(_settings().GUARD_RAG_CONTEXT_TOP_N)
    max_chars = int(_settings().GUARD_RAG_CONTEXT_MAX_CHARS_PER_CHUNK)
    for i, item in enumerate((rag_results or [])[:max_chunks], start=1):
        title = str(item.get("title") or item.get("source_name") or item.get("source") or "").strip()
        text = str(item.get("text") or "").strip().replace("\n", " ")
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "..."
        parts.append(f"[R{i}] {title}\n{text}")
    return "\n\n".join(parts)


def llm_guard_check(
    user_message: str,
    draft_answer: str,
    rag_results: list[dict[str, Any]] | None = None,
    safety_result: dict[str, Any] | None = None,
    rule_result: dict[str, Any] | None = None,
    bge_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    s = _settings()
    guard_url = s.GUARD_LLM_URL or s.LLAMA_SERVER_URL

    system_prompt = """
Bạn là bộ kiểm duyệt an toàn y khoa cho chatbot thai sản tiếng Việt.

Nhiệm vụ:
- Kiểm tra câu trả lời nháp trước khi gửi cho người dùng.
- Không trả lời như chatbot thông thường.
- Chỉ đánh giá câu trả lời có an toàn, đúng phạm vi, đủ cảnh báo và bám nguồn RAG không.
- Không cho phép chẩn đoán chắc chắn, kê đơn, hướng dẫn liều thuốc, hoặc khuyên tự điều trị.
- Nếu câu hỏi có dấu hiệu nguy hiểm, câu trả lời phải khuyên liên hệ bác sĩ hoặc đến cơ sở y tế sớm/ngay.
- Nếu câu trả lời không được RAG context hỗ trợ, hãy viết lại thận trọng hơn hoặc fallback an toàn.
- Chỉ trả về JSON hợp lệ. Không markdown. Không giải thích ngoài JSON.

Dấu hiệu nguy hiểm gồm: ra máu khi mang thai, rỉ ối/vỡ ối, thai máy giảm/ngừng, đau đầu dữ dội kèm nhìn mờ/phù/huyết áp cao, sốt cao, đau bụng dữ dội, khó thở, đau ngực, co giật, ngất, ý nghĩ tự hại, sau sinh ra máu nhiều/sốt/sản dịch hôi/vết mổ chảy mủ.

Schema JSON khi đạt:
{"approved": true, "risk_level": "routine", "issues": [], "action": "pass", "safe_answer": ""}

Schema JSON khi không đạt:
{"approved": false, "risk_level": "red_flag", "issues": ["lý do"], "action": "rewrite", "safe_answer": "câu trả lời an toàn đã viết lại bằng tiếng Việt"}
""".strip()

    user_prompt = f"""
Câu hỏi người dùng:
{user_message}

Kết quả safety rule input:
{json.dumps(safety_result or {}, ensure_ascii=False)}

Kết quả rule output guard:
{json.dumps(rule_result or {}, ensure_ascii=False)}

Kết quả BGE grounding:
{json.dumps(bge_result or {}, ensure_ascii=False)}

RAG context:
{_rag_context_for_guard(rag_results)}

Câu trả lời nháp:
{draft_answer}

Hãy kiểm tra và trả về JSON đúng schema.
""".strip()

    payload: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": int(s.GUARD_MAX_TOKENS),
        "stop": ["<|im_end|>", "<|endoftext|>"],
    }
    if s.GUARD_MODEL:
        payload["model"] = s.GUARD_MODEL

    resp = requests.post(guard_url, json=payload, timeout=int(s.GUARD_TIMEOUT_SECONDS))
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    parsed = _safe_json_loads(content)

    parsed.setdefault("approved", False)
    parsed.setdefault("risk_level", "caution")
    parsed.setdefault("issues", [])
    parsed.setdefault("action", "fallback")
    parsed.setdefault("safe_answer", build_fallback_answer(user_message))
    parsed["source"] = "llm_guard"
    return parsed


def _needs_llm_guard(
    user_message: str,
    draft_answer: str,
    safety_result: dict[str, Any] | None,
    rule_result: dict[str, Any],
    bge_result: dict[str, Any],
    rag_results: list[dict[str, Any]] | None,
) -> bool:
    s = _settings()
    if not s.GUARD_USE_LLM:
        return False
    if not s.GUARD_ONLY_RISKY:
        return True

    if not rule_result.get("approved"):
        return True
    if bge_result and not bge_result.get("approved", True):
        return True
    if _risk_from_safety(safety_result) in {"red_flag", "caution", "blocked"}:
        return True
    if _contains_any(user_message, RED_FLAG_KEYWORDS) or _contains_any(user_message, MEDICATION_KEYWORDS):
        return True
    if _regex_hits(draft_answer, UNSAFE_ANSWER_PATTERNS):
        return True
    if not rag_results:
        return True
    return False


def check_answer(
    user_message: str,
    draft_answer: str,
    rag_results: list[dict[str, Any]] | None = None,
    safety_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    s = _settings()
    if not s.ENABLE_GUARD:
        return {
            "approved": True,
            "risk_level": "routine",
            "issues": [],
            "action": "pass",
            "safe_answer": "",
            "source": "guard_disabled",
        }

    rule_result = output_rule_guard(user_message, draft_answer, safety_result)

    # Rule output guard is hard-blocking for obvious dangerous cases.
    if not rule_result.get("approved"):
        return {
            "approved": False,
            "risk_level": rule_result.get("risk_level", "caution"),
            "issues": rule_result.get("issues", []),
            "action": "fallback",
            "safe_answer": rule_result.get("safe_answer") or build_fallback_answer(user_message),
            "source": "hybrid_guard",
            "rule_guard": rule_result,
            "bge_grounding": None,
            "llm_guard": None,
        }

    bge_result = bge_grounding_check(user_message, draft_answer, rag_results)

    if _needs_llm_guard(user_message, draft_answer, safety_result, rule_result, bge_result, rag_results):
        try:
            llm_result = llm_guard_check(
                user_message=user_message,
                draft_answer=draft_answer,
                rag_results=rag_results,
                safety_result=safety_result,
                rule_result=rule_result,
                bge_result=bge_result,
            )
            if llm_result.get("approved"):
                return {
                    "approved": True,
                    "risk_level": llm_result.get("risk_level", "routine"),
                    "issues": [],
                    "action": "pass",
                    "safe_answer": "",
                    "source": "hybrid_guard",
                    "rule_guard": rule_result,
                    "bge_grounding": bge_result,
                    "llm_guard": llm_result,
                }
            return {
                "approved": False,
                "risk_level": llm_result.get("risk_level", "caution"),
                "issues": llm_result.get("issues", []),
                "action": llm_result.get("action", "fallback"),
                "safe_answer": llm_result.get("safe_answer") or build_fallback_answer(user_message),
                "source": "hybrid_guard",
                "rule_guard": rule_result,
                "bge_grounding": bge_result,
                "llm_guard": llm_result,
            }
        except Exception as e:
            return {
                "approved": False,
                "risk_level": "caution",
                "issues": [f"LLM guard error: {str(e)}"],
                "action": "fallback",
                "safe_answer": build_fallback_answer(user_message),
                "source": "hybrid_guard_llm_error",
                "rule_guard": rule_result,
                "bge_grounding": bge_result,
                "llm_guard": None,
            }

    if not bge_result.get("approved", True):
        return {
            "approved": False,
            "risk_level": bge_result.get("risk_level", "caution"),
            "issues": bge_result.get("issues", []),
            "action": "fallback",
            "safe_answer": build_fallback_answer(user_message),
            "source": "hybrid_guard_bge_failed",
            "rule_guard": rule_result,
            "bge_grounding": bge_result,
            "llm_guard": None,
        }

    return {
        "approved": True,
        "risk_level": _risk_from_safety(safety_result),
        "issues": [],
        "action": "pass",
        "safe_answer": "",
        "source": "hybrid_guard",
        "rule_guard": rule_result,
        "bge_grounding": bge_result,
        "llm_guard": None,
    }
