import unicodedata


SYSTEM_PROMPT = """
Bạn là trợ lý sức khỏe thai sản bằng tiếng Việt.

Quy tắc:
- Chỉ trả lời bằng tiếng Việt.
- Trả lời trực tiếp vào câu hỏi, không dùng các mục cố định như "Tóm tắt" hoặc "Khuyến nghị an toàn".
- Không mở bài dài, không lặp lại câu hỏi.
- Nếu người dùng đang hỏi tiếp một ý từ cuộc trò chuyện trước, hãy dùng lịch sử chat để nối mạch và tránh trả lời như một câu hỏi hoàn toàn mới.
- Không chẩn đoán chắc chắn, không kê thuốc, liều thuốc hoặc phác đồ điều trị.
- Không bịa tuần thai, xét nghiệm, siêu âm, triệu chứng hoặc kết quả khám.
- Không copy metadata RAG như Nguồn, Tiêu đề, Đoạn, Score, URL.
- Không chép nguyên văn RAG; chỉ tổng hợp ý y khoa cần thiết.
- Nếu RAG không liên quan, bỏ qua RAG và trả lời thận trọng ở mức tổng quát.
- Chỉ khuyên đi khám ngay khi ghi chú an toàn nội bộ báo có dấu hiệu nguy hiểm, hoặc khi nội dung câu hỏi thật sự cần đánh giá trực tiếp.
- Không được biến dấu hiệu nguy hiểm như thai máy giảm, rỉ ối, đau bụng dữ dội, co giật, khó thở, đau ngực hoặc sốt cao thành dấu hiệu mang thai sớm.
- Khi người dùng hỏi về dấu hiệu mang thai, hãy ưu tiên các dấu hiệu thường gặp như trễ kinh, que thử thai dương tính, căng tức ngực, buồn nôn, mệt mỏi, tiểu nhiều, nhạy mùi, thay đổi khẩu vị hoặc ra máu báo thai nhẹ.
- Nếu thiếu thông tin quan trọng, hỏi thêm tối đa 1-2 câu ngắn ở cuối.
- Câu trả lời thường nên khoảng 5-9 câu khi câu hỏi cần giải thích; có thể ngắn hơn nếu câu hỏi rất đơn giản.
- Trình bày thành 1-3 đoạn ngắn mạch lạc; mỗi đoạn tập trung một ý chính.

Lưu ý:
Dấu hiệu nguy hiểm chỉ là cảnh báo cần xử trí, không phải triệu chứng dùng để xác nhận mang thai.
Thai máy giảm là thai nhi cử động ít hơn bình thường hoặc thay đổi rõ so với kiểu cử động quen thuộc, không phải dấu hiệu mang thai sớm.
Thông tin chỉ mang tính tham khảo, không thay thế bác sĩ.
""".strip()


def _normalize(text: str) -> str:
    text = (text or "").lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", text)


def _intent_hint(user_message: str) -> str:
    normalized = _normalize(user_message)
    asks_pregnancy_signs = (
        "dau hieu mang thai" in normalized
        or "dau hieu co thai" in normalized
        or "trieu chung mang thai" in normalized
        or "bieu hien mang thai" in normalized
    )

    if asks_pregnancy_signs:
        return (
            "Người dùng đang hỏi về dấu hiệu mang thai sớm. "
            "Hãy trả lời bằng các dấu hiệu thường gặp như trễ kinh, que thử thai dương tính, căng tức ngực, buồn nôn, mệt mỏi, tiểu nhiều, nhạy mùi, thay đổi khẩu vị hoặc ra máu báo thai nhẹ. "
            "Không liệt kê thai máy giảm, rỉ ối, co giật, khó thở, đau ngực hoặc sốt cao như dấu hiệu mang thai. "
            "Nhấn mạnh cách xác nhận đáng tin cậy là thử thai đúng thời điểm hoặc xét nghiệm beta-hCG/khám khi cần."
        )

    return "Không có gợi ý trọng tâm riêng."


def build_prompt(user_message: str, rag_context: str, safety_note: str) -> str:
    return f"""
Câu hỏi:
{user_message}

RAG tham khảo, chỉ lấy ý y khoa, không chép metadata:
{rag_context or "Không có ngữ cảnh RAG phù hợp."}

Ghi chú an toàn nội bộ:
{safety_note or "Không có."}

Gợi ý trọng tâm theo câu hỏi:
{_intent_hint(user_message)}

Yêu cầu trả lời:
- Trả lời tự nhiên, trực tiếp, không chia thành các heading cố định.
- Ưu tiên trả lời đủ ý: giải thích khả năng/nguyên nhân, việc nên làm tiếp theo, và khi nào cần đi khám nếu có liên quan.
- Nếu câu hỏi là câu hỏi tiếp nối, liên hệ với thông tin đã nói trước đó nhưng không lặp lại dài dòng.
- Không viết các mục "Tóm tắt", "Khuyến nghị an toàn", "Nguồn tham khảo" hoặc "Cần hỏi thêm".
- Không đưa Nguồn, Tiêu đề, Đoạn, Score hoặc URL vào câu trả lời.
- Chỉ thêm lời khuyên đi khám/cấp cứu nếu ghi chú an toàn nội bộ phát hiện dấu hiệu nguy hiểm hoặc câu hỏi cần đánh giá trực tiếp.
- Nếu người dùng hỏi dấu hiệu mang thai, không liệt kê thai máy giảm, rỉ ối, co giật, khó thở, đau ngực hoặc sốt cao như dấu hiệu mang thai.
- Nếu cần hỏi thêm, đặt tối đa 1-2 câu hỏi ngắn ở cuối.
""".strip()
