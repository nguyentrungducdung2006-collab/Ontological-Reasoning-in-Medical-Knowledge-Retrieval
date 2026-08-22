# -*- coding: utf-8 -*-
"""
TẦNG 2 - Đánh giá model PhoBERT đã train trên TẬP TEST GIỮ RIÊNG (HOLD_OUT_DIR).

Đây là bước kiểm tra nội bộ CUỐI CÙNG trước khi tốn 1 lượt nộp bài BTC:
HOLD_OUT_DIR chứa 15 file trong nhóm 100 file giống văn phong BTC nhất, đã
bị layer2_split_target100.py tách RIÊNG hoàn toàn khỏi LABELED_DIR ngay từ
đầu - model CHƯA TỪNG thấy các file này trong lúc train (kể cả gián tiếp
qua validation dùng để chọn best checkpoint), nên kết quả seqeval ở đây là
ước lượng khách quan nhất hiện có cho hiệu năng thật trên leaderboard BTC.

Dùng lại toàn bộ hạ tầng (load file, dataset, model, hàm evaluate) từ
layer2_finetune_phobert.py - KHÔNG viết lại logic tokenize/predict, tránh
lệch giữa train và eval (đúng nguyên tắc "đo trên validation nội bộ trước,
không giả định" đã dùng xuyên suốt dự án).

LƯU Ý: đây chỉ là proxy nội bộ theo seqeval (precision/recall/F1 trên
BIO-tag cấp từ) - KHÔNG phải final_score thật của BTC (vốn còn có
assertions/candidates và công thức WER riêng trên field "text" ở tầng
khác). Chỉ dùng để so sánh tương đối giữa các lần train/kiến trúc khác nhau.

Cần: đã train xong bằng layer2_finetune_phobert.py (có model ở MODEL_DIR).
Chạy: python3 layer2_eval_holdout.py
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from layer2_finetune_phobert import (
    ALL_BIO_LABELS,
    BATCH_SIZE,
    PhoBertForTokenClassification,
    PhoBertNERDataset,
    collate_fn,
    evaluate_model,
    load_labeled_files,
)

# Sửa các đường dẫn này trước khi chạy trên Colab
HOLD_OUT_DIR = "/content/drive/MyDrive/btc/claude_labeled_100_holdout_test"
MODEL_DIR = "/content/drive/MyDrive/btc/phobert-ner-finetuned"
RESULT_PATH = "holdout_eval_result.json"


def _to_json_native(obj):
    """seqeval.compute() trả về 1 số field kiểu numpy (vd 'number' là
    numpy.int64) - json.dump không tự serialize được các kiểu này (lỗi thật
    gặp phải: "TypeError: Object of type int64 is not JSON serializable").
    Hàm này đệ quy đổi mọi giá trị numpy trong dict/list về kiểu Python gốc
    trước khi ghi file, không đổi giá trị số."""
    if isinstance(obj, dict):
        return {k: _to_json_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_native(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def main():
    if not os.path.isdir(HOLD_OUT_DIR):
        print(f"LỖI: không tìm thấy '{HOLD_OUT_DIR}' - sửa HOLD_OUT_DIR ở đầu file "
              f"(chạy layer2_split_target100.py trước nếu chưa tách tập test).")
        return
    if not os.path.isdir(MODEL_DIR):
        print(f"LỖI: không tìm thấy model '{MODEL_DIR}' - train trước bằng "
              f"layer2_finetune_phobert.py.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dùng device: {device}")

    print(f"Đọc dữ liệu test giữ riêng từ {HOLD_OUT_DIR} ...")
    rows = load_labeled_files(HOLD_OUT_DIR)
    print(f"Đọc được {len(rows)} file test hợp lệ: {[r['file'] for r in rows]}")
    if not rows:
        print("LỖI: không đọc được file hợp lệ nào trong HOLD_OUT_DIR.")
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = PhoBertForTokenClassification.from_pretrained_dir(MODEL_DIR, len(ALL_BIO_LABELS))
    model.eval().to(device)

    ds = PhoBertNERDataset(rows, tokenizer)
    pad_id = tokenizer.pad_token_id or 0
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id))

    metrics = evaluate_model(model, loader, device)

    print("\n=== KẾT QUẢ TRÊN TẬP TEST GIỮ RIÊNG (HOLD_OUT_DIR, "
          f"{len(rows)} file) ===")
    print(f"overall_precision = {metrics['overall_precision']:.4f}")
    print(f"overall_recall    = {metrics['overall_recall']:.4f}")
    print(f"overall_f1        = {metrics['overall_f1']:.4f}")
    print(f"overall_accuracy  = {metrics['overall_accuracy']:.4f}")

    print("\nChi tiết theo từng loại khái niệm:")
    for key, val in metrics.items():
        if key.startswith("overall_") or not isinstance(val, dict):
            continue
        print(
            f"  {key}: precision={val['precision']:.4f} recall={val['recall']:.4f} "
            f"f1={val['f1']:.4f} (số lượng thật trong test={val['number']})"
        )

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(_to_json_native(metrics), f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu kết quả đầy đủ vào {RESULT_PATH}")
    print(
        "\nLƯU Ý: đây là proxy seqeval nội bộ (15 file), KHÔNG phải final_score thật của "
        "BTC - chỉ dùng để so sánh tương đối giữa các lần train/kiến trúc khác nhau, "
        "trước khi quyết định có đáng tốn 1 lượt nộp bài thật hay không."
    )


if __name__ == "__main__":
    main()
