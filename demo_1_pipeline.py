"""
============================================================
  DEMO 1: PIPELINE TỰ ĐỘNG — Clean → Verify → DM3
  Nhóm 15 - UIT | Môn: Phương pháp mô hình hóa
============================================================
Luồng:
  DM1 (dữ liệu thô)
    → Agent gọi clean_data()     ← Function Calling
    → Agent gọi verify_data()    ← Function Calling
    → Nếu FAIL → tự chạy lại    ← Agentic loop
    → Nếu PASS → lưu ra knowledge_base.json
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
# DM1 — Đọc dữ liệu thô từ file raw_data.txt
# ─────────────────────────────────────────────
def load_raw_data(filepath="raw_data.txt"):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        return lines
    except FileNotFoundError:
        print(f"❌ Không tìm thấy file {filepath}")
        exit(1)

RAW_DATA_DM1 = load_raw_data()

# ─────────────────────────────────────────────
# SYSTEM PROMPTS
# ─────────────────────────────────────────────
SYSTEM_PROMPT_CLEAN = """Bạn là AI Agent chuyên làm sạch dữ liệu văn bản tiếng Việt.

NHIỆM VỤ: Chuẩn hóa dữ liệu chính sách đào tạo đại học.

QUY TẮC:
1. Viết hoa chữ cái đầu câu, danh từ riêng (UIT, GPA)
2. Viết đầy đủ "Sinh viên" thay vì "sv", "SV"
3. Sửa lỗi chính tả (tiếng Việt không dấu → có dấu)
4. Loại bỏ khoảng trắng thừa
5. KHÔNG thay đổi bất kỳ con số nào

BẮT BUỘC: Gọi hàm clean_data() với kết quả."""

SYSTEM_PROMPT_VERIFY = """Bạn là AI Agent kiểm soát chất lượng dữ liệu.

NHIỆM VỤ: Kiểm tra dữ liệu sau khi đã làm sạch.

TIÊU CHÍ (thang điểm 0.0 đến 1.0):
- Chính tả và viết hoa đúng chuẩn     (25%)
- Không còn viết tắt "sv", "SV"        (25%)
- Số liệu nhất quán, có đơn vị rõ     (30%)
- Câu văn rõ ràng, dễ đọc             (20%)

NGƯỠNG: >= 0.85 thì PASS | < 0.85 thì FAIL

BẮT BUỘC: Gọi hàm verify_data() với kết quả đánh giá."""

# ─────────────────────────────────────────────
# TOOLS — định nghĩa dạng Gemini schema
# ─────────────────────────────────────────────
TOOL_CLEAN = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="clean_data",
            description="Làm sạch và chuẩn hóa văn bản chính sách tiếng Việt",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "cleaned_text": types.Schema(
                        type=types.Type.STRING,
                        description="Văn bản sau khi làm sạch"
                    ),
                    "changes_made": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Danh sách thay đổi đã thực hiện"
                    ),
                },
                required=["cleaned_text", "changes_made"]
            )
        )
    ]
)

TOOL_VERIFY = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="verify_data",
            description="Kiểm tra chất lượng dữ liệu đã làm sạch",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "verdict": types.Schema(
                        type=types.Type.STRING,
                        description="PASS hoặc FAIL"
                    ),
                    "quality_score": types.Schema(
                        type=types.Type.NUMBER,
                        description="Điểm chất lượng từ 0.0 đến 1.0"
                    ),
                    "issues_found": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Các vấn đề còn tồn tại"
                    ),
                },
                required=["verdict", "quality_score", "issues_found"]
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

def step(msg):
    print(f"\n▶  {msg}")
    time.sleep(1)

# ─────────────────────────────────────────────
# AGENT CLEAN
# ─────────────────────────────────────────────
def agent_clean(raw_text):
    header("⚙️  AGENT CLEAN — Function Calling")

    print(f"\n📋 SYSTEM PROMPT đang dùng:")
    print("─"*40)
    print(SYSTEM_PROMPT_CLEAN)
    print("─"*40)
    pause(3)

    step("Đang gửi dữ liệu thô cho Agent...")

    response = client.models.generate_content(
        model=MODEL,
        contents=f"Làm sạch dữ liệu sau:\n\n{raw_text}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT_CLEAN,
            tools=[TOOL_CLEAN],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            )
        )
    )

    for part in response.candidates[0].content.parts:
        if part.function_call and part.function_call.name == "clean_data":
            args = dict(part.function_call.args)
            print(f"\n✅ Agent đã gọi hàm: clean_data()")
            pause(1)
            print(f"\n📝 Các thay đổi Agent thực hiện:")
            for i, change in enumerate(args.get("changes_made", []), 1):
                print(f"   {i}. {change}")
                time.sleep(0.4)
            return args

    return {"cleaned_text": raw_text, "changes_made": []}

# ─────────────────────────────────────────────
# AGENT VERIFY
# ─────────────────────────────────────────────
def agent_verify(cleaned_text):
    header("🔍 AGENT VERIFY — Function Calling")

    print(f"\n📋 SYSTEM PROMPT đang dùng:")
    print("─"*40)
    print(SYSTEM_PROMPT_VERIFY)
    print("─"*40)
    pause(3)

    step("Đang kiểm tra chất lượng dữ liệu...")

    response = client.models.generate_content(
        model=MODEL,
        contents=f"Kiểm tra chất lượng dữ liệu sau:\n\n{cleaned_text}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT_VERIFY,
            tools=[TOOL_VERIFY],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            )
        )
    )

    for part in response.candidates[0].content.parts:
        if part.function_call and part.function_call.name == "verify_data":
            args = dict(part.function_call.args)
            verdict = args.get("verdict", "UNKNOWN")
            score = float(args.get("quality_score", 0))

            print(f"\n✅ Agent đã gọi hàm: verify_data()")
            pause(1)
            print(f"\n📊 Kết quả kiểm tra:")
            print(f"   Verdict      : {'✅ PASS' if verdict == 'PASS' else '❌ FAIL'}")
            print(f"   Quality Score: {score:.2f} / 1.0")

            issues = args.get("issues_found", [])
            if issues:
                print(f"\n⚠️  Vấn đề phát hiện:")
                for issue in issues:
                    print(f"   • {issue}")
            pause(2)
            return args

    return {"verdict": "FAIL", "quality_score": 0, "issues_found": []}

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run():
    print("\n" + "★"*60)
    print("  DEMO 1 (GEMINI): PIPELINE TỰ ĐỘNG — Clean → Verify → DM3")
    print("  Nhóm 15 | UIT | Lê Khắc Thịnh")
    print("★"*60)
    pause(2)

    header("📁 DM1 — DỮ LIỆU THÔ (chưa xử lý)")
    print("\nDữ liệu DM1 có nhiều lỗi: viết tắt, thiếu dấu, khoảng trắng thừa...\n")
    for i, line in enumerate(RAW_DATA_DM1, 1):
        print(f"  {i:02}. {line}")
        time.sleep(0.3)
    pause(3)

    raw_text = "\n".join(RAW_DATA_DM1)
    max_retries = 3
    attempt = 0
    dm3_text = None
    cleaned_text = raw_text

    while attempt < max_retries:
        attempt += 1

        header(f"🔄 VÒNG LẶP AGENTIC — Lần thử {attempt}/{max_retries}")
        pause(1)

        clean_result = agent_clean(raw_text)
        cleaned_text = clean_result.get("cleaned_text", raw_text)

        print(f"\n📄 DM2 — Dữ liệu sau Clean (lần {attempt}):")
        print("─"*40)
        for line in cleaned_text.strip().split("\n")[:5]:
            if line.strip():
                print(f"  • {line.strip()}")
        print(f"  ...")
        pause(2)

        verify_result = agent_verify(cleaned_text)

        if verify_result.get("verdict") == "PASS":
            dm3_text = cleaned_text
            print(f"\n✅ DỮ LIỆU ĐẠT CHUẨN sau {attempt} lần xử lý!")
            pause(1)
            break
        else:
            if attempt < max_retries:
                print(f"\n🔁 Chưa đạt — Agent tự động RE-RUN (lần {attempt + 1})...")
                pause(2)

    if dm3_text is None:
        dm3_text = cleaned_text

    header("💾 LƯU DM3 → knowledge_base.json")
    pause(1)

    chunks = [line.strip() for line in dm3_text.strip().split("\n") if line.strip()]
    knowledge_base = {
        "source": "Chính sách đào tạo UIT 2024",
        "processed_by": "Demo 1 (Gemini) — Agentic Pipeline",
        "total_chunks": len(chunks),
        "chunks": [{"id": i, "text": chunk} for i, chunk in enumerate(chunks)]
    }

    with open("knowledge_base.json", "w", encoding="utf-8") as f:
        json.dump(knowledge_base, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Đã lưu {len(chunks)} chunks vào knowledge_base.json")
    print(f"\nNội dung DM3 (đã sạch):")
    print("─"*40)
    for chunk in knowledge_base["chunks"]:
        print(f"  {chunk['id']+1:02}. {chunk['text']}")
        time.sleep(0.3)

    print("\n" + "★"*60)
    print("  DEMO 1 HOÀN TẤT")
    print("  → Chạy tiếp: python demo_2_function_calling_gemini.py")
    print("★"*60)


if __name__ == "__main__":
    run()