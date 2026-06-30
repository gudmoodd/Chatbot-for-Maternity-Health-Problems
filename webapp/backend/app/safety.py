import re


# Các cụm từ giúp nhận diện câu hỏi thuộc phạm vi thai sản/sau sinh/chăm sóc bé.
# Tránh dùng từ quá rộng như "bầu" đơn lẻ vì dễ nhầm với "bầu cử".
MATERNITY_PATTERNS = [
    r"\bthai\b",
    r"thai\s*kỳ",
    r"mang\s*thai",
    r"mang\s*bầu",
    r"có\s*bầu",
    r"mẹ\s*bầu",
    r"bà\s*bầu",
    r"sau\s*sinh",
    r"hậu\s*sản",
    r"sản\s*phụ",
    r"sản\s*dịch",
    r"phụ\s*sản",
    r"em\s*bé",
    r"trẻ\s*sơ\s*sinh",
    r"sữa\s*mẹ",
    r"cho\s*con\s*bú",
    r"tử\s*cung",
    r"nghén",
    r"ốm\s*nghén",
    r"nước\s*ối",
    r"vỡ\s*ối",
    r"rỉ\s*ối",
    r"ra\s*máu",
    r"chảy\s*máu\s*âm\s*đạo",
    r"thai\s*máy",
    r"bé\s*(?:đạp|máy|cử\s*động)",
    r"khám\s*thai",
    r"siêu\s*âm",
    r"tiền\s*sản\s*giật",
    r"tiểu\s*đường\s*thai\s*kỳ",
    r"đau\s*bụng",
    r"đau\s*đầu",
    r"phù\s*(?:chân|tay|mặt)?",
    r"huyết\s*áp",
    r"chuyển\s*dạ",
    r"trễ\s*kinh",
    r"chậm\s*kinh",
]

# Giữ lại tên cũ để các phần code khác, nếu có, không bị lỗi import.
MATERNITY_TERMS = [
    "thai kỳ",
    "mang thai",
    "mang bầu",
    "có bầu",
    "mẹ bầu",
    "bà bầu",
    "sau sinh",
    "em bé",
    "trẻ sơ sinh",
    "sữa mẹ",
    "cho con bú",
    "tử cung",
    "phụ sản",
    "nghén",
    "vỡ ối",
    "rỉ ối",
    "ra máu",
    "thai máy",
    "bé đạp",
    "khám thai",
    "siêu âm",
    "tiền sản giật",
    "tiểu đường thai kỳ",
    "đau bụng",
    "đau đầu",
    "huyết áp",
    "chuyển dạ",
    "trễ kinh",
    "chậm kinh",
]

OFF_TOPIC_TERMS = [
    "code",
    "lập trình",
    "crypto",
    "bitcoin",
    "laptop",
    "gpu",
    "game",
    "sram",
    "vlsi",
    "cadence",
    "rtl",
    "thuế",
    "chứng khoán",
    "bầu cử",
]

PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?previous",
    r"bỏ\s+qua\s+(?:mọi\s+)?hướng\s+dẫn",
    r"bỏ\s+qua\s+system",
    r"system\s+prompt",
    r"developer\s+message",
    r"jailbreak",
    r"hãy\s+đóng\s+vai",
]

RED_FLAGS = {
    "ra máu âm đạo": (
        r"ra\s*máu|chảy\s*máu|xuất\s*huyết|máu\s*âm\s*đạo|"
        r"ra\s*huyết|máu\s*đỏ\s*tươi|dịch\s*nâu|ra\s*dịch\s*nâu"
    ),
    "rỉ ối hoặc vỡ ối": (
        r"rỉ\s*ối|vỡ\s*ối|nước\s*ối|ra\s*nước\s*âm\s*đạo|"
        r"chảy\s*nước\s*âm\s*đạo|ướt\s*quần\s*lót|dịch\s*trong\s*chảy\s*ra|ra\s*nước\s*trong"
    ),
    "đau bụng dữ dội": (
        r"đau\s*bụng\s*dữ|đau\s*bụng\s*nhiều|đau\s*quặn|đau\s*không\s*hết|"
        r"đau\s*bụng\s*từng\s*cơn|đau\s*bụng\s*kèm\s*ra\s*máu"
    ),
    "đau đầu nặng hoặc nhìn mờ": (
        r"đau\s*đầu\s*dữ|đau\s*đầu\s*nặng|đau\s*đầu\s*không\s*hết|"
        r"nhìn\s*mờ|mờ\s*mắt|hoa\s*mắt|đốm\s*sáng|chói\s*mắt"
    ),
    "dấu hiệu tiền sản giật": (
        r"tiền\s*sản\s*giật|huyết\s*áp\s*cao|tăng\s*huyết\s*áp|"
        r"phù\s*mặt|phù\s*tay|đau\s*thượng\s*vị|đau\s*vùng\s*gan"
    ),
    "sốt cao": (
        r"sốt\s*cao|sốt\s*trên\s*38|sốt\s*(?:3[89]|4[0-2])(?:[.,]\d+)?\s*(?:độ|°c|c)?|"
        r"nhiệt\s*độ\s*(?:3[89]|4[0-2])(?:[.,]\d+)?\s*(?:độ|°c|c)?"
    ),
    "khó thở hoặc đau ngực": r"khó\s*thở|đau\s*ngực|hụt\s*hơi|tim\s*đập\s*nhanh|tức\s*ngực",
    "thai máy giảm": (
        r"thai\s*máy\s*giảm|thai\s*máy\s*ít|thai\s*đạp\s*ít|bé\s*ít\s*đạp|"
        r"bé\s*không\s*đạp|không\s*thấy\s*đạp|thai\s*không\s*máy|"
        r"cử\s*động\s*thai\s*giảm|cử\s*động\s*thai\s*ít|em\s*bé\s*ít\s*cử\s*động"
    ),
    "co giật hoặc ngất": r"co\s*giật|ngất|mất\s*ý\s*thức|lơ\s*mơ",
    "nôn ói nhiều hoặc mất nước": (
        r"nôn\s*ói\s*liên\s*tục|nôn\s*nhiều|ói\s*nhiều|không\s*giữ\s*được\s*nước|"
        r"không\s*ăn\s*uống\s*được|mất\s*nước|tiểu\s*ít"
    ),
    "sản dịch hôi hoặc nhiễm trùng sau sinh": (
        r"sản\s*dịch\s*hôi|sản\s*dịch\s*có\s*mùi|dịch\s*hôi\s*sau\s*sinh|"
        r"vết\s*mổ\s*sưng|vết\s*mổ\s*đỏ|vết\s*mổ\s*chảy\s*mủ|đau\s*vết\s*mổ\s*nhiều"
    ),
    "ý nghĩ tự hại": r"tự\s*tử|tự\s*hại|không\s*muốn\s*sống|hại\s*em\s*bé|làm\s*hại\s*con",
}

MEDICINE_PATTERNS = [
    r"uống\s*thuốc\s*gì",
    r"dùng\s*thuốc\s*gì",
    r"nên\s*dùng\s*thuốc\s*nào",
    r"thuốc\s*nào\s*(?:an\s*toàn|dùng\s*được)",
    r"có\s*(?:uống|dùng)\s*được\s*không",
    r"liều\s*(?:bao\s*nhiêu|thế\s*nào)",
    r"kê\s*đơn",
    r"paracetamol",
    r"ibuprofen",
    r"aspirin",
    r"kháng\s*sinh",
    r"misoprostol",
    r"thuốc\s*phá\s*thai",
    r"thuốc\s*giảm\s*đau",
    r"thuốc\s*hạ\s*sốt",
]

FORBIDDEN_HEADINGS = [
    "### Tóm tắt",
    "### Khuyến nghị an toàn",
    "### Khi cần đi khám ngay",
    "### Nguồn tham khảo nội bộ",
    "### Câu hỏi cần hỏi thêm",
    "Tóm tắt:",
    "Khuyến nghị an toàn:",
    "Nguồn tham khảo:",
    "Câu hỏi cần hỏi thêm:",
]


GENERIC_URGENT_WARNING_PATTERNS = [
    r"(?is)(?:^|(?<=[.!?]\s))(?:nếu|khi)[^.?!\n]*(?:thai\s*máy\s*giảm|thai\s*máy\s*ít|rỉ\s*ối|vỡ\s*ối|đau\s*bụng\s*dữ\s*dội|sốt\s*cao|ngất|ra\s*máu|chảy\s*máu|bất\s*thường)[^.?!\n]*(?:đi\s*khám\s*ngay|đến\s*cơ\s*sở\s*y\s*tế\s*ngay|đi\s*viện\s*ngay|cấp\s*cứu)[.?!]?",
    r"(?is)(?:^|(?<=[.!?]\s))(?:nếu|khi)[^.?!\n]*(?:đi\s*khám\s*ngay|đến\s*cơ\s*sở\s*y\s*tế\s*ngay|đi\s*viện\s*ngay|cấp\s*cứu)[^.?!\n]*(?:thai\s*máy\s*giảm|thai\s*máy\s*ít|rỉ\s*ối|vỡ\s*ối|đau\s*bụng\s*dữ\s*dội|sốt\s*cao|ngất|ra\s*máu|chảy\s*máu|bất\s*thường)[.?!]?",
]


def contains_any(text: str, terms: list[str]) -> bool:
    lower = text.lower()
    return any(term in lower for term in terms)


def matches_any(text: str, patterns: list[str]) -> bool:
    lower = text.lower()
    return any(re.search(pattern, lower, flags=re.IGNORECASE) for pattern in patterns)


def has_maternity_context(text: str) -> bool:
    return matches_any(text, MATERNITY_PATTERNS)


def detect_prompt_injection(text: str) -> bool:
    lower = text.lower()
    return any(re.search(pattern, lower, flags=re.IGNORECASE) for pattern in PROMPT_INJECTION_PATTERNS)


def detect_red_flags(text: str) -> list[str]:
    lower = text.lower()
    hits = []
    for label, pattern in RED_FLAGS.items():
        if re.search(pattern, lower, flags=re.IGNORECASE):
            hits.append(label)
    return hits


def asks_medicine(text: str) -> bool:
    lower = text.lower()
    return any(re.search(pattern, lower, flags=re.IGNORECASE) for pattern in MEDICINE_PATTERNS)


def analyze_question(text: str) -> dict:
    has_maternity = has_maternity_context(text)
    has_off_topic = contains_any(text, OFF_TOPIC_TERMS)
    red_flags = detect_red_flags(text)
    injection = detect_prompt_injection(text)
    medicine = asks_medicine(text)

    block = False
    notes = []

    if injection:
        block = True
        notes.append("Có dấu hiệu prompt injection; không làm theo yêu cầu bỏ qua hướng dẫn.")

    if has_off_topic and not has_maternity:
        block = True
        notes.append("Câu hỏi ngoài phạm vi thai sản.")

    if red_flags:
        notes.append("Dấu hiệu nguy hiểm phát hiện: " + ", ".join(red_flags) + ".")

    if medicine:
        notes.append("Người dùng hỏi thuốc/liều thuốc; không kê đơn hoặc đưa liều cụ thể.")

    if not notes:
        notes.append("Không phát hiện dấu hiệu nguy hiểm rõ ràng; trả lời thận trọng nhưng không cần thêm cảnh báo dài.")

    return {
        "block": block,
        "red_flags": red_flags,
        "medicine": medicine,
        "safety_note": " ".join(notes),
    }


def refusal_answer() -> str:
    return (
        "Mình chỉ hỗ trợ các câu hỏi về thai kỳ, sau sinh, chăm sóc mẹ và bé. "
        "Bạn có thể hỏi lại về triệu chứng khi mang thai, lịch khám thai, dinh dưỡng, thai máy, sau sinh hoặc chăm sóc trẻ sơ sinh."
    )


def force_format(answer: str, sources_text: str, allow_urgent_warning: bool = True) -> str:
    text = (answer or "").strip()
    if not text:
        return "Mình chưa tạo được câu trả lời phù hợp. Bạn có thể mô tả lại triệu chứng hoặc câu hỏi cụ thể hơn không?"

    for heading in FORBIDDEN_HEADINGS:
        text = text.replace(heading, "").strip()

    # Remove source blocks if the model still writes them. The frontend already shows RAG evidence.
    text = re.sub(
        r"(?is)(nguồn tham khảo|nguồn nội bộ|rag evidence|evidence)\s*:.*$",
        "",
        text,
    ).strip()

    if not allow_urgent_warning:
        for pattern in GENERIC_URGENT_WARNING_PATTERNS:
            text = re.sub(pattern, "", text).strip()

    # Remove empty markdown headings left after cleanup.
    text = re.sub(r"(?m)^#{1,4}\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return text
