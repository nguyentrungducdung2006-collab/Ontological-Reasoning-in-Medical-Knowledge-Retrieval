# -*- coding: utf-8 -*-
"""
TẦNG 4 - FILE CHẠY THẬT (đọc input/ghi output). Trước đây layer4_rule_
assertions.py / layer4_llm_assertions.py / layer4_pipeline.py CHỈ định nghĩa
hàm xử lý + demo bằng dữ liệu giả trong RAM (__main__), KHÔNG có chỗ nào đọc
file input thật hoặc ghi file output thật ra đĩa - đây là file bù đúng chỗ
thiếu đó.

QUY ƯỚC THƯ MỤC (giữ đúng cách layer2_postprocess.py đang dùng để nhất
quán toàn pipeline):
  - INPUT_TEXT_DIR : chứa văn bản gốc, mỗi file "<tên>.txt" (dùng lại cùng
    thư mục đã dùng ở layer2_postprocess.py).
  - ENTITIES_INPUT_DIR : chứa entity ĐÃ CÓ từ tầng trước, mỗi file
    "<tên>.json" là 1 LIST entity {"text","type","position"} - mặc định trỏ
    tới CLEAN_OUTPUT_DIR của layer2_postprocess.py (output Tầng 2 sau hậu
    xử lý); nếu có dùng thêm Tầng 3 thì đổi trỏ sang thư mục output Tầng 3.
  - OUTPUT_DIR : nơi ghi kết quả cuối - mỗi file "<tên>.json" là entity list
    y hệt input nhưng entity thuộc TRIỆU_CHỨNG/CHẨN_ĐOÁN/THUỐC có thêm field
    "assertions" (list tên cờ đang bật, [] nếu không cờ nào).

CHẾ ĐỘ CHẠY (đúng tinh thần "đo từng phần trước khi gộp" xuyên suốt dự án):
  - USE_LLM = False -> CHỈ Tầng 4a (rule), không load LLM, chạy được ngay
    không cần GPU - dùng để đo/nộp thử bản rule-only trước.
  - USE_LLM = True  -> Tầng 4a + Tầng 4b (LLM xác nhận ca không chắc, model
    hiện dùng Qwen3.5-9B - xem layer4_llm_assertions.py). Cần chạy
    layer4_test_llm_call.py trước để xác nhận cơ chế gọi model hoạt động
    đúng, rồi mới bật USE_LLM=True ở đây.

Cần: layer1_preprocess.py, layer4_rule_assertions.py, layer4_pipeline.py
cùng thư mục (+ layer4_llm_assertions.py nếu USE_LLM=True).

Chạy: python3 layer4_run.py
"""

import json
import os

from layer4_pipeline import add_assertions

INPUT_TEXT_DIR = "/content/drive/MyDrive/btc/input"
ENTITIES_INPUT_DIR = "/content/drive/MyDrive/btc/model1_output_phobert_clean"
OUTPUT_DIR = "/content/drive/MyDrive/btc/model1_output_final_assertions"

USE_LLM = False  # đổi True sau khi đã test layer4_test_llm_call.py thành công


def main():
    if not os.path.isdir(INPUT_TEXT_DIR):
        print(f"LỖI: không tìm thấy '{INPUT_TEXT_DIR}'.")
        return
    if not os.path.isdir(ENTITIES_INPUT_DIR):
        print(f"LỖI: không tìm thấy '{ENTITIES_INPUT_DIR}'.")
        return

    llm_generator = None
    if USE_LLM:
        from layer4_llm_assertions import _load_llm

        print("Đang load LLM (Tầng 4b, Qwen3.5-9B)...")
        llm_generator = _load_llm()  # (generator, tokenizer)
        print("Load xong.\n")
    else:
        print("USE_LLM=False - CHỈ chạy Tầng 4a (rule), bỏ qua Tầng 4b.\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    json_files = sorted(f for f in os.listdir(ENTITIES_INPUT_DIR) if f.endswith(".json"))
    print(f"Xử lý {len(json_files)} file từ {ENTITIES_INPUT_DIR} -> {OUTPUT_DIR}")

    total_entities, total_uncertain, total_llm_fixed = 0, 0, 0
    for fname in json_files:
        txt_path = os.path.join(INPUT_TEXT_DIR, fname.replace(".json", ".txt"))
        if not os.path.isfile(txt_path):
            print(f"  {fname}: CẢNH BÁO không tìm thấy text gốc tương ứng '{txt_path}' - bỏ qua.")
            continue
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()
        entities = json.load(open(os.path.join(ENTITIES_INPUT_DIR, fname), encoding="utf-8"))

        result = add_assertions(text, entities, llm_generator=llm_generator, use_llm=USE_LLM)

        with open(os.path.join(OUTPUT_DIR, fname), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        total_entities += len(entities)

    print(f"\nXong. Kết quả tại {OUTPUT_DIR}/ - {ENTITIES_INPUT_DIR} gốc không bị đụng tới.")


if __name__ == "__main__":
    main()
