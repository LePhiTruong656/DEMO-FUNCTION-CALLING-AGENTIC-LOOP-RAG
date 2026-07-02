# HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY DEMO AGENTIC RAG (NHÓM 15 - SE101)

### Bước 1 — Cài đặt phần mềm cơ bản
1. Vào `python.org` → Download và cài đặt Python .
2. Tải và cài đặt Visual Studio Code (VS Code).
3. Mở Command Prompt (CMD), gõ `python --version` để kiểm tra.

### Bước 2 — Lấy API Key (Google Gemini)
1. Truy cập: `aistudio.google.com`.
2. Nhấn vào nút **Get API key**.

### Bước 3 — Mở thư mục bằng VS Code & Cài thư viện
1. Chuột phải vào thư mục `Demo` → Chọn **Open with VS Code**.
2. Mở Terminal trong VS Code bằng phím tắt: Ctrl +  ` .
3. Cài đặt thư viện AI của Google bằng lệnh sau rồi nhấn Enter:
pip install google-genai

### Bước 5 — Cấu hình API Key (QUAN TRỌNG: KHÔNG DÙNG LỆNH SET)
Để tránh lỗi biến môi trường, hãy gắn thẳng Key vào file code:
1. Mở file `demo_1_pipeline.py`.
2. Tìm dòng khai báo `client` (khoảng dòng 21) và thay thế bằng mã này:

client = genai.Client(api_key="PASTE_API_KEY_CỦA_BẠN_VÀO_ĐÂY")

3. Làm tương tự với file `demo_2_function_calling.py`.


### Bước 6 — Chạy Demo 1: Tự động hóa Pipeline (Clean & Verify)
Tại Terminal của VS Code, gõ lệnh:
python demo_1_pipeline.py

* **Kết quả:** Hệ thống sẽ tự động sinh ra file `knowledge_base.json`.

### Bước 7 — Chạy Demo 2: Agent gọi hàm (Function Calling)
Sau khi Demo 1 chạy xong, gõ tiếp lệnh:
python demo_2_function_calling.py

Luồng hoạt động:
Demo 1:
  raw_data.txt (DM1)
    → Agent Clean()    ← Function Calling
    → Agent Verify()   ← Function Calling
    → FAIL → tự RE-RUN
    → PASS → knowledge_base.json (DM3)

Demo 2:
  knowledge_base.json
    → Agent nhận câu hỏi
    → Gọi search_policy()   ← Function Calling
    → Tìm trong DB
    → Trả lời sinh viên
