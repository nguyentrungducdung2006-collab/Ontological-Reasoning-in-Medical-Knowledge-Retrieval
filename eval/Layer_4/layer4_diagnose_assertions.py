# -*- coding: utf-8 -*-
"""
TẦNG 4 - SOI CHI TIẾT lỗi assertions trên ENTITY THẬT (không phải ground
truth) - tách rõ NGUYÊN NHÂN cho mỗi ca sai, vì layer4_eval_holdout_real.py
chỉ đếm TP/FP/FN/TN theo cờ, KHÔNG cho biết 1 ca "bỏ sót" (FN) là do:
  (a) TẦNG 2 không hề trích được entity đó ra (BỎ SÓT Ở TẦNG 2 - không phải
      lỗi Tầng 4, sửa rule Tầng 4a vô ích vì không có entity để gán cờ),
  (b) Entity có nhưng bị NHẦM LOẠI (vd bị đoán thành TÊN_XÉT_NGHIỆM thay vì
      CHẨN_ĐOÁN - add_assertions() không xử lý loại này nên assertions luôn
      rỗng, không phải lỗi rule),
  (c) Entity đúng loại nhưng RULE THẬT SỰ SAI (bỏ sót cờ dù có đủ dữ liệu để
      xét) - CHỈ trường hợp này mới cần sửa layer4_rule_assertions.py.

Tương tự cho FALSE POSITIVE (rule gán cờ dù ground truth không có) - luôn
in ra kèm ngữ cảnh vì công thức chấm điểm chính thức phạt RẤT NẶNG false
positive (0 điểm toàn bộ entity đó nếu ground truth rỗng mà dự đoán không
rỗng), nên đáng chú ý hơn false negative dù số lượng ít hơn.

CÁCH DÙNG: sửa GT_PATH/INPUT_TEXT_DIR/REAL_ENTITIES_DIR/FLAG bên dưới rồi
chạy: python3 layer4_diagnose_assertions.py
"""

import os

from layer4_eval_holdout import INPUT_TEXT_DIR, _load_ground_truth
from layer4_eval_holdout_real import _load_real_entities, _overlaps, _strip_extra_fields
from layer4_pipeline import add_assertions
from layer4_rule_assertions import ASSERTION_TYPES

GT_PATH = "claude_labeled_100_holdout_test"
REAL_ENTITIES_DIR = "real_entities"
FLAGS_TO_CHECK = ["isNegated", "isFamily", "isHistorical"]
CONTEXT_CHARS = 50
MAX_EXAMPLES_PER_CATEGORY = 15


def _find_overlapping_real(gt_entity, real_entities):
    ts, te = gt_entity["position"]
    for re_ in real_entities:
        rs, re_end = re_["position"]
        if _overlaps(ts, te, rs, re_end):
            return re_
    return None


def diagnose_false_negatives(gt_files, real_entities_by_fname, flag):
    """Với mỗi GT entity CÓ cờ `flag` = True, phân loại lý do nếu dự đoán
    KHÔNG có cờ đó (bao gồm cả trường hợp dự đoán ĐÚNG - in riêng để đối
    chiếu tỉ lệ)."""
    categories = {"ĐÚNG": [], "BỎ SÓT Ở TẦNG 2": [], "NHẦM LOẠI": [], "RULE SAI": []}

    for fname, text, gt_entities in gt_files:
        real_raw = real_entities_by_fname.get(fname)
        if real_raw is None:
            continue
        input_entities = _strip_extra_fields(real_raw)
        processed = add_assertions(text, input_entities, llm_generator=None, use_llm=False)

        for gt_e in gt_entities:
            if gt_e["type"] not in ASSERTION_TYPES:
                continue
            gt_flags = set(gt_e.get("assertions", []) or [])
            if flag not in gt_flags:
                continue

            match = _find_overlapping_real(gt_e, input_entities)
            s, e = gt_e["position"]
            ctx = text[max(0, s - CONTEXT_CHARS) : min(len(text), e + CONTEXT_CHARS)]

            if match is None:
                categories["BỎ SÓT Ở TẦNG 2"].append((fname, gt_e["text"], ctx))
                continue
            if match["type"] not in ASSERTION_TYPES:
                categories["NHẦM LOẠI"].append((fname, gt_e["text"], match["type"], ctx))
                continue

            # entity đúng loại - lấy assertions THẬT mà add_assertions() gán
            # (khớp lại theo VỊ TRÍ TRONG LIST, không dùng .index() vì có thể
            # có 2 entity giống hệt nhau về nội dung - .index() sẽ luôn trả
            # về entity ĐẦU TIÊN, sai nếu match không phải là entity đó).
            match_idx = next(i for i, e in enumerate(input_entities) if e is match)
            pred_flags = set(processed[match_idx].get("assertions", []) or [])
            if flag in pred_flags:
                categories["ĐÚNG"].append((fname, gt_e["text"], ctx))
            else:
                categories["RULE SAI"].append((fname, gt_e["text"], ctx))

    return categories


def diagnose_false_positives(gt_files, real_entities_by_fname, flag):
    """Ca RULE gán cờ `flag` dù ground truth entity chồng lấn KHÔNG có cờ
    đó (hoặc không có ground truth chồng lấn nào cả - dự đoán thừa hẳn)."""
    examples = []
    for fname, text, gt_entities in gt_files:
        real_raw = real_entities_by_fname.get(fname)
        if real_raw is None:
            continue
        input_entities = _strip_extra_fields(real_raw)
        processed = add_assertions(text, input_entities, llm_generator=None, use_llm=False)

        for real_e, pred_e in zip(input_entities, processed):
            if real_e["type"] not in ASSERTION_TYPES:
                continue
            pred_flags = set(pred_e.get("assertions", []) or [])
            if flag not in pred_flags:
                continue
            s, e = real_e["position"]
            gt_overlap = None
            for gt_e in gt_entities:
                gs, ge = gt_e["position"]
                if _overlaps(s, e, gs, ge):
                    gt_overlap = gt_e
                    break
            gt_flags = set(gt_overlap.get("assertions", []) or []) if gt_overlap else set()
            if flag not in gt_flags:
                ctx = text[max(0, s - CONTEXT_CHARS) : min(len(text), e + CONTEXT_CHARS)]
                gt_desc = f"GT chồng lấn: {gt_overlap['type']} {gt_overlap.get('assertions')!r}" if gt_overlap else "KHÔNG có GT nào chồng lấn"
                examples.append((fname, real_e["text"], ctx, gt_desc))
    return examples


def main():
    gt_files = _load_ground_truth(GT_PATH, INPUT_TEXT_DIR)
    real_entities = _load_real_entities(REAL_ENTITIES_DIR)
    print(f"Đã load {len(gt_files)} file GT, {len(real_entities)} file entity thật.\n")

    for flag in FLAGS_TO_CHECK:
        print(f"\n{'=' * 20} CỜ: {flag} {'=' * 20}")

        print(f"\n--- FALSE NEGATIVE (GT có {flag}=True) - phân loại nguyên nhân ---")
        cats = diagnose_false_negatives(gt_files, real_entities, flag)
        for cat_name, items in cats.items():
            print(f"  {cat_name}: {len(items)} ca")
        for cat_name in ("BỎ SÓT Ở TẦNG 2", "NHẦM LOẠI", "RULE SAI"):
            items = cats[cat_name]
            if items:
                print(f"\n  Ví dụ '{cat_name}' (tối đa {MAX_EXAMPLES_PER_CATEGORY}):")
                for ex in items[:MAX_EXAMPLES_PER_CATEGORY]:
                    print(f"    [{ex[0]}] '{ex[1]}' | ...{ex[-1]}...")

        print(f"\n--- FALSE POSITIVE (rule gán {flag} dù GT không có) ---")
        fps = diagnose_false_positives(gt_files, real_entities, flag)
        print(f"  Tổng: {len(fps)} ca")
        for fname, etext, ctx, gt_desc in fps[:MAX_EXAMPLES_PER_CATEGORY]:
            print(f"    [{fname}] '{etext}' | {gt_desc} | ...{ctx}...")


if __name__ == "__main__":
    if not os.path.isdir(REAL_ENTITIES_DIR) and REAL_ENTITIES_DIR == "real_entities":
        print("Đây là file chạy thật trên Colab - sửa GT_PATH/REAL_ENTITIES_DIR ở đầu file trước khi chạy.")
    else:
        main()
