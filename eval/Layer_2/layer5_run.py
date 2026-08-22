# -*- coding: utf-8 -*-
"""
TẦNG 5 - FILE CHẠY THẬT (đọc input/ghi output), gộp cả 5a (THUỐC -> RxNorm)
và 5b (CHẨN_ĐOÁN -> ICD-10). Cùng quy ước thư mục với layer4_run.py:

  - INPUT_TEXT_DIR    : văn bản gốc, mỗi file "<tên>.txt".
  - ENTITIES_INPUT_DIR: entity ĐÃ CÓ "assertions" từ layer4_run.py (OUTPUT_DIR
    của layer4_run.py) - mỗi file "<tên>.json".
  - OUTPUT_DIR        : kết quả CUỐI CÙNG (đủ assertions + candidates) -
    đây là thư mục dùng để đóng gói nộp bài.

CHẾ ĐỘ CHẠY:
  - USE_ICD10_EMBEDDING = True -> tải sentence-transformers, tính/nạp cache
    embedding 15.617 mã ICD-10 (chỉ tính 1 lần, sau đó cache .npy). Tắt =
    chỉ dùng fuzzy match (nhanh hơn, không cần GPU, đủ tốt cho phần lớn ca).
  - USE_ICD10_LLM = True -> dùng Qwen3.5-9B (LOAD LẠI từ layer4_llm_
    assertions._load_llm() nếu Tầng 4 chưa load sẵn) để chọn lọc/mở rộng
    candidate ICD-10 cuối cùng. Cần GPU. Tắt = dùng thẳng top-1 candidate
    từ fuzzy/embedding (an toàn, không cần GPU, nhưng không "mở rộng thêm
    mã liên quan" như đề bài khuyến khích).

Cần: layer5_thuoc_rxnorm.py, layer5_chandoan_icd10.py cùng thư mục (+
layer4_llm_assertions.py nếu USE_ICD10_LLM=True).

Chạy: python3 layer5_run.py
"""

import json
import os

from layer5_thuoc_rxnorm import add_rxnorm_candidates, load_cache, save_cache
from layer5_chandoan_icd10 import (
    add_icd10_candidates,
    build_embedding_index,
    build_icd10_llm_generator,
    load_icd10_table,
)

INPUT_TEXT_DIR = "/content/drive/MyDrive/btc/input"
ENTITIES_INPUT_DIR = "/content/drive/MyDrive/btc/model1_output_final_assertions"
OUTPUT_DIR = "/content/drive/MyDrive/btc/model1_output_final_full"
RXNORM_CACHE_PATH = "/content/drive/MyDrive/btc/rxnorm_cache.json"
ICD10_TABLE_CACHE_PATH = "/content/drive/MyDrive/btc/icd10_vn_flat.json"
ICD10_EMBEDDING_CACHE_PATH = "/content/drive/MyDrive/btc/icd10_vn_embeddings.npy"

# LỊCH SỬ: từng để USE_ICD10_LLM=False mặc định, dùng thẳng top-1 fuzzy/
# embedding lọc qua MIN_CONFIDENT_SCORE. Đo trên 47 chẩn đoán thật cho
# thấy ĐIỂM FUZZY (kể cả sau khi đổi WRatio->token_set_ratio) KHÔNG tách
# được ca đúng/sai - cả 2 loại đều rơi vào dải 74-100 (vd "Thiếu men
# G6PD" đúng ở 78.3, "Bệnh phổi kẽ"->"...HIV..." sai ở 100.0) - nên
# KHÔNG có ngưỡng số nào giải quyết gốc vấn đề. Bật LLM để LLM dùng hiểu
# biết lâm sàng loại các ca sai như trên - LLM chỉ được CHỌN trong pool
# đã tra được (không tự bịa mã), vẫn có lưới an toàn xác thực lại.
USE_ICD10_EMBEDDING = True   # đổi False nếu chỉ muốn fuzzy match (nhanh hơn)
USE_ICD10_LLM = True         # cần GPU + layer4_llm_assertions.py cùng thư mục (dùng lại Qwen đã load ở Tầng 4)

# RESUME sau khi mất GPU giữa chừng (Colab ngắt runtime/hết quota): nếu
# True, BỎ QUA file đã có sẵn output trong OUTPUT_DIR - chỉ xử lý tiếp
# phần CÒN THIẾU, không chạy lại LLM cho các file đã xong (đỡ tốn GPU).
# CHÚ Ý: nếu bạn vừa ĐỔI CODE (model/threshold/scorer...) giữa 2 lần chạy,
# ĐẶT VỀ False (hoặc xoá OUTPUT_DIR) 1 lần để tránh trộn lẫn output cũ
# (logic cũ) với output mới (logic mới) trong cùng thư mục nộp bài.
SKIP_EXISTING_OUTPUT = True


def main():
    if not os.path.isdir(INPUT_TEXT_DIR):
        print(f"LỖI: không tìm thấy '{INPUT_TEXT_DIR}'.")
        return
    if not os.path.isdir(ENTITIES_INPUT_DIR):
        print(f"LỖI: không tìm thấy '{ENTITIES_INPUT_DIR}' - chạy layer4_run.py trước.")
        return

    print("Đang nạp bảng ICD-10 VN (cache nếu đã có)...")
    icd10_table = load_icd10_table(cache_path=ICD10_TABLE_CACHE_PATH)
    print(f"  -> {len(icd10_table)} mã lá.")

    embedding_model, embeddings = None, None
    if USE_ICD10_EMBEDDING:
        print("Đang nạp/tính embedding ICD-10 VN (chỉ tính lần đầu, sau đó dùng cache)...")
        embedding_model, embeddings = build_embedding_index(icd10_table, cache_path=ICD10_EMBEDDING_CACHE_PATH)

    llm_call = None
    if USE_ICD10_LLM:
        from layer4_llm_assertions import _load_base_model

        # LỖI THẬT ĐÃ GẶP: dùng NHẦM _load_llm() (generator gắn CỨNG schema
        # AssertionBatchResult của Tầng 4b) cho việc chọn mã ICD-10 - outlines
        # vẫn ép output đúng khuôn đó bất kể prompt, ra JSON hợp lệ nhưng
        # KHÔNG có key "codes" -> add_icd10_candidates() luôn nhận candidates
        # rỗng một cách ẢO cho MỌI chẩn đoán (không phải LLM chủ động từ
        # chối thật). Sửa: dùng _load_base_model() (model+tokenizer THÔ,
        # chưa gắn schema) rồi tự gắn schema RIÊNG (ICD10Selection) qua
        # build_icd10_llm_generator() - dùng CHUNG model, không tốn thêm
        # VRAM, không load lại trọng số.
        print("Đang load LLM (Qwen3.5-9B) cho bước chọn lọc ICD-10...")
        model, tokenizer = _load_base_model()
        generator = build_icd10_llm_generator(model)

        def llm_call(prompt):
            messages = [{"role": "user", "content": prompt}]
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            return generator(formatted, max_new_tokens=200)

        print("Load xong.")

    rxnorm_cache = load_cache(RXNORM_CACHE_PATH)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    json_files = sorted(f for f in os.listdir(ENTITIES_INPUT_DIR) if f.endswith(".json"))
    print(f"\nXử lý {len(json_files)} file từ {ENTITIES_INPUT_DIR} -> {OUTPUT_DIR}")

    n_skipped = 0
    for fname in json_files:
        out_path = os.path.join(OUTPUT_DIR, fname)
        if SKIP_EXISTING_OUTPUT and os.path.isfile(out_path):
            n_skipped += 1
            continue

        txt_path = os.path.join(INPUT_TEXT_DIR, fname.replace(".json", ".txt"))
        if not os.path.isfile(txt_path):
            print(f"  {fname}: CẢNH BÁO không tìm thấy text gốc tương ứng '{txt_path}' - bỏ qua.")
            continue
        entities = json.load(open(os.path.join(ENTITIES_INPUT_DIR, fname), encoding="utf-8"))

        print(f"  {fname}:")
        entities = add_rxnorm_candidates(entities, cache=rxnorm_cache)
        entities = add_icd10_candidates(
            entities, icd10_table, embedding_model=embedding_model, embeddings=embeddings, llm_call=llm_call
        )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(entities, f, ensure_ascii=False, indent=2)

        # Lưu cache RxNorm SAU MỖI FILE (không đợi hết vòng lặp) - nếu GPU bị
        # ngắt giữa chừng, các lượt tra RxNorm đã làm không bị mất.
        save_cache(rxnorm_cache, RXNORM_CACHE_PATH)

    if n_skipped:
        print(f"\n(Đã bỏ qua {n_skipped} file đã có sẵn output từ lần chạy trước - SKIP_EXISTING_OUTPUT=True)")
    print(f"Xong. Kết quả CUỐI CÙNG (assertions + candidates) tại {OUTPUT_DIR}/ - dùng để đóng gói nộp bài.")


if __name__ == "__main__":
    main()
