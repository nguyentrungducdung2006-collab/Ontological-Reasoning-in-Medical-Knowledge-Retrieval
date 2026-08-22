# -*- coding: utf-8 -*-
"""
TẦNG 2 - Soi lỗi CỤ THỂ của model trên 1 loại khái niệm (mặc định
TÊN_XÉT_NGHIỆM) trên tập test giữ riêng (HOLD_OUT_DIR).

VÌ SAO CẦN FILE NÀY: seqeval chỉ cho biết precision/recall/f1 tổng, không
cho biết LỖI THẬT nằm ở đâu. Trước khi quyết định có nên chuẩn bị thêm dữ
liệu train riêng cho 1 loại khái niệm hay không, cần phân loại lỗi thành:

  - "BỎ SÓT"        : model không đoán ra gì ở vị trí entity thật (recall
                       thấp) -> thêm data loại này CÓ THỂ giúp.
  - "NHẦM LOẠI"      : model đoán đúng span nhưng gán sai type (vd đúng ra
                       là TÊN_XÉT_NGHIỆM nhưng model đoán CHẨN_ĐOÁN hoặc
                       KẾT_QUẢ_XÉT_NGHIỆM) -> đây là lỗi PHÂN BIỆT RANH
                       GIỚI SCHEMA giữa 2 loại, không phải thiếu số lượng -
                       thêm nhiều ví dụ loại này mà không xem lại các cặp
                       dễ nhầm thường KHÔNG giải quyết được vấn đề.
  - "LỆCH RANH GIỚI" : đúng loại nhưng span lệch vài ký tự đầu/cuối -> vấn
                       đề tokenize/boundary, không phải thiếu data.
  - "DỰ ĐOÁN THỪA"   : model đoán ra loại này ở chỗ không nên có (false
                       positive) -> đây là vấn đề PRECISION - thêm data
                       cùng loại còn có thể làm model "tự tin sai" hơn nếu
                       không kèm ví dụ âm (đúng là không phải entity).

Script CHỈ liệt kê/thống kê, KHÔNG tự sửa gì hay tự kết luận nên làm gì -
đúng nguyên tắc "đo trước, không giả định" của dự án: quyết định hướng đi
dựa trên phân bố lỗi thật in ra dưới đây.

Dùng lại đúng logic predict_document (overlap-chunk) từ
layer2_export_phobert.py - không viết lại, tránh lệch với script export
thật dùng để nộp bài.

Cần: đã train xong model (MODEL_DIR) và có HOLD_OUT_DIR (15 file JSON gán
nhãn gốc {"text":..,"entities":[...]}, dùng làm ground truth).
Chạy: python3 layer2_diagnose_errors.py
"""

import json
import os

import torch
from transformers import AutoTokenizer

from layer2_finetune_phobert import ALL_BIO_LABELS, PhoBertForTokenClassification
from layer2_export_phobert import predict_document
from layer2_postprocess import extend_trailing_paren, filter_out_of_schema, fix_unbalanced_paren

# Sửa các đường dẫn này trước khi chạy trên Colab
HOLD_OUT_DIR = "/content/drive/MyDrive/btc/claude_labeled_100_holdout_test"
MODEL_DIR = "/content/drive/MyDrive/btc/phobert-ner-finetuned"

# Đổi thành None để soi lỗi của TẤT CẢ loại khái niệm cùng lúc, hoặc chọn 1
# trong 5 tên đầy đủ (đúng chính tả, có dấu):
# "TRIỆU_CHỨNG", "CHẨN_ĐOÁN", "THUỐC", "TÊN_XÉT_NGHIỆM", "KẾT_QUẢ_XÉT_NGHIỆM"
TARGET_TYPE = None

# KẾT QUẢ ĐO THẬT (15 file holdout, TARGET_TYPE=None) đã xác nhận:
#   - filter_out_of_schema RIÊNG: DỰ ĐOÁN THỪA 124->114, mọi chỉ số khác
#     giữ NGUYÊN -> rule SẠCH, an toàn, nên dùng (đã bật mặc định trong
#     layer2_postprocess.py main()).
#   - extend_trailing_paren (rule (b), gộp chung với fix_unbalanced_paren
#     trong hàm cũ extend_parenthetical_spans) RIÊNG: phá 4 ĐÚNG thành LỆCH
#     RANH GIỚI, thêm 2 DỰ ĐOÁN THỪA mới, chỉ sửa 1 BỎ SÓT -> NET NEGATIVE,
#     KHÔNG bật mặc định. fix_unbalanced_paren (rule (a)) CHƯA đo riêng -
#     bật APPLY_FIX_UNBALANCED=True, APPLY_EXTEND_TRAILING=False để đo rule
#     (a) một mình trước khi quyết định có giữ nó không.
APPLY_FILTER = False           # filter_out_of_schema - lọc thủ thuật điều trị (đã xác nhận an toàn)
APPLY_FIX_UNBALANCED = False   # rule (a) - sửa ngoặc mở dở dang (chưa đo riêng)
APPLY_EXTEND_TRAILING = False  # rule (b) - nối ngoặc theo sau (đã đo net negative, không khuyến nghị bật)


def _overlaps(a_s, a_e, b_s, b_e):
    return a_s < b_e and b_s < a_e


def diagnose_file(fname, true_entities, pred_entities, target_type):
    """So khớp true_entities (ground truth) với pred_entities (model đoán)
    theo OVERLAP vị trí (không cần khớp tuyệt đối), trả về list dòng log đã
    phân loại lỗi. In kèm luôn để xem trực tiếp theo từng file."""
    lines = []
    true_target = [e for e in true_entities if target_type is None or e["type"] == target_type]

    matched_pred_idx = set()
    for te in true_target:
        ts, te_end = te["position"]
        best = None
        for pi, pe in enumerate(pred_entities):
            ps, pe_end = pe["position"]
            if _overlaps(ts, te_end, ps, pe_end):
                best = (pi, pe)
                break
        if best is None:
            lines.append(
                f"  [BỎ SÓT] '{te['text']}' [{ts}:{te_end}] - model không đoán ra gì ở vị trí này"
            )
            continue
        pi, pe = best
        ps, pe_end = pe["position"]
        matched_pred_idx.add(pi)
        if pe["type"] != te["type"]:
            lines.append(
                f"  [NHẦM LOẠI] true='{te['text']}' [{ts}:{te_end}] ({te['type']}) "
                f"-> model đoán {pe['type']} '{pe['text']}' [{ps}:{pe_end}]"
            )
        elif (ps, pe_end) != (ts, te_end):
            lines.append(
                f"  [LỆCH RANH GIỚI] true='{te['text']}' [{ts}:{te_end}] "
                f"vs pred='{pe['text']}' [{ps}:{pe_end}] (đúng loại {te['type']}, sai span)"
            )
        else:
            lines.append(f"  [ĐÚNG] '{te['text']}' [{ts}:{te_end}] ({te['type']})")

    for pi, pe in enumerate(pred_entities):
        if (target_type is not None and pe["type"] != target_type) or pi in matched_pred_idx:
            continue
        ps, pe_end = pe["position"]
        overlap_true = next(
            (t for t in true_entities if _overlaps(ps, pe_end, *t["position"])), None
        )
        if overlap_true:
            lines.append(
                f"  [DỰ ĐOÁN THỪA] model đoán {pe['type']} '{pe['text']}' [{ps}:{pe_end}] "
                f"nhưng ground truth ở đó là {overlap_true['type']} '{overlap_true['text']}'"
            )
        else:
            lines.append(
                f"  [DỰ ĐOÁN THỪA] model đoán {pe['type']} '{pe['text']}' [{ps}:{pe_end}] "
                f"- không khớp entity thật nào ở đây"
            )

    if lines:
        print(f"\n=== {fname} ===")
        for l in lines:
            print(l)
    return lines


def main():
    if not os.path.isdir(HOLD_OUT_DIR):
        print(f"LỖI: không tìm thấy '{HOLD_OUT_DIR}' - sửa HOLD_OUT_DIR ở đầu file.")
        return
    if not os.path.isdir(MODEL_DIR):
        print(f"LỖI: không tìm thấy model '{MODEL_DIR}' - train trước bằng "
              f"layer2_finetune_phobert.py.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dùng device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = PhoBertForTokenClassification.from_pretrained_dir(MODEL_DIR, len(ALL_BIO_LABELS))
    model.eval().to(device)

    fnames = sorted(f for f in os.listdir(HOLD_OUT_DIR) if f.endswith(".json"))
    print(f"Soi lỗi loại: {TARGET_TYPE or 'TẤT CẢ'} trên {len(fnames)} file test "
          f"(filter: {'BẬT' if APPLY_FILTER else 'TẮT'}, "
          f"fix_unbalanced: {'BẬT' if APPLY_FIX_UNBALANCED else 'TẮT'}, "
          f"extend_trailing: {'BẬT' if APPLY_EXTEND_TRAILING else 'TẮT'})\n")

    counts = {"ĐÚNG": 0, "BỎ SÓT": 0, "NHẦM LOẠI": 0, "LỆCH RANH GIỚI": 0, "DỰ ĐOÁN THỪA": 0}
    for fname in fnames:
        data = json.load(open(os.path.join(HOLD_OUT_DIR, fname), encoding="utf-8"))
        text = data["text"]
        true_entities = data["entities"]
        pred_entities = predict_document(text, model, tokenizer, device)
        if APPLY_FILTER:
            pred_entities, _dropped = filter_out_of_schema(pred_entities, text)
        if APPLY_FIX_UNBALANCED:
            pred_entities = fix_unbalanced_paren(pred_entities, text)
        if APPLY_EXTEND_TRAILING:
            pred_entities = extend_trailing_paren(pred_entities, text)
        lines = diagnose_file(fname, true_entities, pred_entities, TARGET_TYPE)
        for l in lines:
            for tag in counts:
                if f"[{tag}]" in l:
                    counts[tag] += 1
                    break

    print("\n=== TỔNG KẾT ===")
    for tag, c in counts.items():
        print(f"  {tag}: {c}")
    print(
        "\nGợi ý đọc kết quả: nếu 'BỎ SÓT' chiếm đa số -> thêm data loại này có thể "
        "giúp. Nếu 'NHẦM LOẠI' chiếm đa số -> xem cụ thể model hay nhầm sang loại nào "
        "(in ở trên) rồi rà lại quy tắc gán nhãn giữa 2 loại đó, thêm data KHÔNG chắc "
        "giúp. Nếu 'DỰ ĐOÁN THỪA' nhiều -> đây là vấn đề precision, thêm data dương "
        "cùng loại có thể làm model tự tin sai hơn."
    )


if __name__ == "__main__":
    main()
