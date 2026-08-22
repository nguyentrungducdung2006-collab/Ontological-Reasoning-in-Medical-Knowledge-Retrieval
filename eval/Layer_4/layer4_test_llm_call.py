# -*- coding: utf-8 -*-
"""
TẦNG 4b - TEST RIÊNG cơ chế gọi LLM (constrained JSON qua outlines), TÁCH
KHỎI nội dung nghiệp vụ - đúng bài học đã rút ra ở Tầng 3: luôn xác nhận cơ
chế gọi model hoạt động đúng bằng 1 batch NHỎ, GIẢ trước khi chạy pipeline
đầy đủ trên dữ liệu thật.

Chạy file này TRƯỚC khi chạy layer4_pipeline.py. Nếu 2 batch demo dưới đây
chạy xong không lỗi và trả về đúng đủ id cho từng batch -> cơ chế gọi model
(load model + outlines.generate.json + parse) đã đúng, lỗi gì tiếp theo
(nếu có) chắc chắn thuộc phần nội dung/prompt, không phải cơ chế gọi model.

Chạy: python3 layer4_test_llm_call.py
"""

from layer4_llm_assertions import _load_llm, confirm_assertions_batch

# 2 batch nhỏ, không liên quan gì tới dữ liệu BTC thật - chỉ để xác nhận
# cơ chế gọi model chạy được và trả đúng định dạng.
DEMO_BATCH_1 = [
    (1, "sốt", "TRIỆU_CHỨNG", "Bệnh nhân không sốt."),
    (2, "đau đầu", "TRIỆU_CHỨNG", "Bệnh nhân kêu đau đầu nhiều."),
]
DEMO_BATCH_2 = [
    (1, "tăng huyết áp", "CHẨN_ĐOÁN", "Tiền sử gia đình có bố mắc tăng huyết áp."),
    (2, "đái tháo đường", "CHẨN_ĐOÁN", "Bệnh nhân được chẩn đoán đái tháo đường."),
    (3, "paracetamol", "THUỐC", "Bệnh nhân đang dùng paracetamol giảm đau."),
]


def main():
    print("Đang load LLM (Tầng 4b)...")
    generator_and_tokenizer = _load_llm()  # (generator, tokenizer)
    print("Load xong.\n")

    for i, batch in enumerate([DEMO_BATCH_1, DEMO_BATCH_2], 1):
        print(f"--- Batch demo {i} ({len(batch)} entity) ---")
        for item in batch:
            print(f"  {item}")
        result = confirm_assertions_batch(batch, generator_and_tokenizer)
        print(f"KẾT QUẢ: {result}")
        expected_ids = {item[0] for item in batch}
        if set(result.keys()) == expected_ids:
            print("OK - đủ và đúng id cho batch này.\n")
        else:
            print(
                f"CẢNH BÁO - thiếu/lệch id (mong đợi {expected_ids}, "
                f"nhận được {set(result.keys())}) - kiểm tra lại prompt/model.\n"
            )

    print("Xong - nếu cả 2 batch đều 'OK', cơ chế gọi model Tầng 4b đã hoạt động đúng.")


if __name__ == "__main__":
    main()
