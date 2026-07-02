"""
============================================================
  DEMO 2: FUNCTION CALLING — Agent truy vấn chính sách UIT
  Nhóm 15 - UIT | Môn: Phương pháp mô hình hóa
============================================================
Luồng:
  Câu hỏi → Agent phân tích
           → Gọi search_policy()     ← Function Calling
           → Nhận kết quả từ DB
           → Tổng hợp và trả lời
============================================================
"""

import json
import time
import os
from google import genai
from google.genai import types

client = genai.Client(api_key="YOUR_GEMINI_API_KEY")  # Thay bằng API key của bạn tại aistudio.google.com
MODEL = "gemini-2.5-flash"

# ─────────────────────────────────────────────
# LOAD knowledge base từ Demo 1
# ─────────────────────────────────────────────
def load_knowledge_base():
    try:
        with open("knowledge_base.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print("❌ Không tìm thấy knowledge_base.json")
        print("   → Hãy chạy demo_1_pipeline_gemini.py trước!")
        exit(1)

# ─────────────────────────────────────────────
# HÀM SEARCH thật sự (phía Python xử lý)
# ─────────────────────────────────────────────
def search_policy(query: str, knowledge_base: dict, top_k: int = 3) -> list:
    query_words = set(query.lower().split())
    scored = []
    for chunk in knowledge_base["chunks"]:
        chunk_words = set(chunk["text"].lower().split())
        overlap = len(query_words & chunk_words)
        if overlap > 0:
            scored.append((overlap, chunk["text"]))
    scored.sort(reverse=True)
    return [text for _, text in scored[:top_k]]

# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """Bạn là trợ lý tư vấn học vụ của Trường Đại học Công nghệ Thông tin UIT.

NHIỆM VỤ: Trả lời câu hỏi của sinh viên về chính sách đào tạo.

QUY TẮC:
1. Khi cần tra cứu thông tin → gọi hàm search_policy() với từ khóa phù hợp
2. Chỉ trả lời dựa trên thông tin tìm được từ hàm — không bịa thêm
3. Nếu không tìm thấy → nói thẳng "Không có thông tin này trong cơ sở dữ liệu"
4. Trả lời ngắn gọn, rõ ràng, thân thiện với sinh viên

LƯU Ý QUAN TRỌNG:
- RAG được dùng ở đây để BỔ SUNG TRI THỨC NỘI BỘ
- Không phải để "giảm ảo giác" — mà để cung cấp thông tin chính xác từ nguồn nội bộ UIT"""

# ─────────────────────────────────────────────
# TOOL definition
# ─────────────────────────────────────────────
TOOL_SEARCH = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_policy",
            description=(
                "Tìm kiếm thông tin trong cơ sở tri thức chính sách đào tạo UIT 2024. "
                "Dùng khi cần tra cứu quy định về tín chỉ, GPA, học bổng, cảnh báo học vụ, "
                "học phí, điều kiện tốt nghiệp, hoặc bất kỳ chính sách nào của trường."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Từ khóa tìm kiếm, ví dụ: 'tín chỉ tốt nghiệp', 'học bổng GPA'"
                    ),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Lý do Agent cần tìm thông tin này"
                    ),
                },
                required=["query", "reason"]
            )
        )
    ]
)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def pause(s=2):
    time.sleep(s)

def header(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")

# ─────────────────────────────────────────────
# HÀM XỬ LÝ 1 CÂU HỎI — Multi-turn với function calling
# ─────────────────────────────────────────────
def ask(question: str, knowledge_base: dict):
    header(f"💬 CÂU HỎI: {question}")
    pause(1)

    # Gemini dùng chat session để giữ lịch sử hội thoại
    chat = client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[TOOL_SEARCH],
        )
    )

    max_turns = 5
    turn = 0
    response = chat.send_message(question)

    while turn < max_turns:
        turn += 1
        function_calls_found = False

        for part in response.candidates[0].content.parts:
            if part.function_call:
                function_calls_found = True
                func_name = part.function_call.name
                func_args = dict(part.function_call.args)
                query_used = func_args.get("query", "")
                reason = func_args.get("reason", "")

                print(f"\n🔧 Agent quyết định gọi hàm: {func_name}()")
                print(f"   Từ khóa tìm: \"{query_used}\"")
                print(f"   Lý do       : {reason}")
                pause(2)

                results = search_policy(query_used, knowledge_base)

                print(f"\n📚 Kết quả từ DB ({len(results)} chunks):")
                for r in results:
                    print(f"   • {r}")
                pause(2)

                # Gửi kết quả function call lại cho Agent
                result_text = "\n".join(results) if results else "Không tìm thấy thông tin liên quan."
                response = chat.send_message(
                    types.Part.from_function_response(
                        name=func_name,
                        response={"result": result_text}
                    )
                )

        # Không còn function call → Agent đã có câu trả lời
        if not function_calls_found:
            for part in response.candidates[0].content.parts:
                if part.text and part.text.strip():
                    print(f"\n💡 TRẢ LỜI CỦA AGENT:")
                    print("─"*40)
                    print(part.text.strip())
                    print("─"*40)
                    pause(3)
            break

    if turn >= max_turns:
        print("\n⚠️  Đã đạt giới hạn số lượt — kết thúc câu hỏi này.")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run():
    print("\n" + "★"*60)
    print("  DEMO 2 (GEMINI): FUNCTION CALLING — Agent tư vấn học vụ UIT")
    print("  Nhóm 15 | UIT | Lê Khắc Thịnh")
    print("★"*60)
    pause(2)

    header("📦 LOAD KNOWLEDGE BASE từ Demo 1")
    kb = load_knowledge_base()
    print(f"\n✅ Đã load: {kb['source']}")
    print(f"   Tổng chunks: {kb['total_chunks']}")
    print(f"   Xử lý bởi  : {kb['processed_by']}")
    pause(3)

    header("📋 SYSTEM PROMPT của Agent")
    print(SYSTEM_PROMPT)
    pause(4)

    questions = [
        "Tôi cần tích lũy bao nhiêu tín chỉ để tốt nghiệp?",
        "GPA bao nhiêu thì được học bổng loại giỏi?",
        "Điều kiện bị cảnh báo học vụ là gì?",
        "Tôi vắng bao nhiêu buổi thì bị cấm thi?",
    ]

    header("🎯 BẮT ĐẦU DEMO FUNCTION CALLING")
    print(f"\nAgent sẽ tự quyết định gọi hàm nào để trả lời {len(questions)} câu hỏi.\n")
    pause(2)

    for i, q in enumerate(questions, 1):
        print(f"\n{'─'*60}")
        print(f"  Câu hỏi {i}/{len(questions)}")
        ask(q, kb)
        pause(2)

    print("\n" + "★"*60)
    print("  DEMO 2 HOÀN TẤT")
    print("  → Agent đã dùng Function Calling để tra cứu DB")
    print("  → RAG bổ sung tri thức nội bộ UIT — không bịa thông tin")
    print("★"*60)


if __name__ == "__main__":
    run()