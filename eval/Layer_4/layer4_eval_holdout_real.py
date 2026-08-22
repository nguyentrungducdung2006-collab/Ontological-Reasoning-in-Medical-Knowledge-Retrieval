# -*- coding: utf-8 -*-
"""
TẦNG 4 - ĐO TRÊN ENTITY THẬT (không phải ground truth) - bản mở rộng của
layer4_eval_holdout.py.

LÝ DO VIẾT FILE NÀY: layer4_eval_holdout.py đo Tầng 4 trên entity GROUND
TRUTH (đúng tuyệt đối vị trí/loại) để cô lập chất lượng riêng của Tầng 4 -
kết quả cho thấy RULE+LLM tốt hơn rõ so với baseline (72.84% vs 67.9%).
NHƯNG bài nộp thật vẫn cho J_assertion THẤP HƠN "không đánh assertions"
(37.3324 vs 38.5215) - nghi ngờ: entity THẬT từ phobert-base (còn lỗi NHẦM
LOẠI/LỆCH RANH GIỚI) tương tác khác với Tầng 4 so với entity hoàn hảo. File
này đo TRỰC TIẾP trên entity thật (do model dự đoán, không phải ground
truth) để xác nhận/bác bỏ nghi ngờ đó - không tốn thêm lượt nộp bài.

CÁCH GHÉP: entity THẬT được khớp với entity GROUND TRUTH theo OVERLAP vị
trí (giống hệt cách layer2_diagnose_errors.py làm) - nếu 1 entity ground
truth:
  - BỎ SÓT (không có entity thật nào chồng lấn)  -> coi predicted assertions
    = rỗng (hệ thống không tạo ra gì ở đó để mà gán assertions).
  - NHẦM LOẠI (entity thật chồng lấn nhưng type không thuộc ASSERTION_TYPES,
    vd bị đoán nhầm thành TÊN_XÉT_NGHIỆM) -> add_assertions() sẽ KHÔNG gán
    field "assertions" cho nó (đúng hành vi thật của pipeline) -> coi như
    rỗng.
  - ĐÚNG/LỆCH RANH GIỚI (entity thật chồng lấn, type đúng 1 trong 3 loại
    ASSERTION_TYPES) -> lấy đúng "assertions" mà add_assertions() gán cho
    entity thật đó.
Cách làm này mô phỏng ĐÚNG những gì đang xảy ra trong layer4_run.py thật -
không có bước "sửa hộ" nào.

CÁCH DÙNG:
  - GT_PATH: file .zip hoặc thư mục ground truth (giống layer4_eval_holdout.py).
  - REAL_ENTITIES_DIR: thư mục chứa 15 file entity THẬT (mỗi file 1 LIST
    entity {"text","type","position",...} - CHÍNH LÀ output thật của Tầng 2
    (+postprocess), không phải ground truth) - tên file phải khớp ground
    truth (2.json, 10.json, ...).
  - USE_LLM: giống layer4_eval_holdout.py.

Chạy: python3 layer4_eval_holdout_real.py
"""

import json
import os

from layer4_eval_holdout import (
    ASSERTION_FLAGS,
    INPUT_TEXT_DIR,
    _Counter,
    _load_ground_truth,
    _print_counter,
)
from layer4_pipeline import add_assertions
from layer4_rule_assertions import ASSERTION_TYPES

GT_PATH = "claude_labeled_100_holdout_test_with_assertions.zip"
REAL_ENTITIES_DIR = "real_entities"  # sửa đường dẫn này cho khớp máy bạn
USE_LLM = False  # đổi True nếu đã có GPU + muốn đo thêm rule+LLM
# Nếu INPUT_TEXT_DIR import từ layer4_eval_holdout không đúng máy bạn, sửa
# thẳng ở đó (layer4_eval_holdout.py) hoặc gán đè biến này trước khi gọi main().


def _overlaps(a_s, a_e, b_s, b_e):
    return a_s < b_e and b_s < a_e


def _load_real_entities(dir_path):
    """Trả về dict {fname: [entity,...]} - mỗi file là 1 LIST entity thật
    (KHÔNG có "text" - text lấy từ ground truth, vì cùng 1 tài liệu gốc)."""
    out = {}
    for name in sorted(os.listdir(dir_path)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(dir_path, name), encoding="utf-8") as f:
            out[name] = json.load(f)
    return out


def _strip_extra_fields(entities):
    """Bỏ field 'assertions'/'candidates' có sẵn (nếu file thật đã có, vd từ
    bản nộp trước) - PHẢI xoá để add_assertions() tính lại từ đầu, không lẫn
    kết quả cũ."""
    out = []
    for e in entities:
        e2 = {k: v for k, v in e.items() if k not in ("assertions", "candidates")}
        out.append(e2)
    return out


def _predicted_flags_for_gt(gt_entity, processed_real_entities):
    """Khớp gt_entity với entity THẬT (đã chạy add_assertions()) theo
    OVERLAP - trả về set tên cờ dự đoán, RỖNG nếu BỎ SÓT hoặc NHẦM LOẠI
    (không có field 'assertions')."""
    ts, te = gt_entity["position"]
    for pe in processed_real_entities:
        ps, pe_end = pe["position"]
        if _overlaps(ts, te, ps, pe_end):
            return set(pe.get("assertions", []) or [])
    return set()


def evaluate(gt_files, real_entities_by_fname, mode_name, llm_generator=None, use_llm=False):
    print(f"\n=== {mode_name} ===")
    counters = {flag: _Counter() for flag in ASSERTION_FLAGS}
    exact_match_correct = 0
    exact_match_total = 0
    n_missing_file = 0

    for fname, text, gt_entities in gt_files:
        real_raw = real_entities_by_fname.get(fname)
        if real_raw is None:
            n_missing_file += 1
            continue
        input_entities = _strip_extra_fields(real_raw)

        if mode_name.startswith("BASELINE"):
            processed = [dict(e) for e in input_entities]
            for e in processed:
                if e["type"] in ASSERTION_TYPES:
                    e["assertions"] = []
        else:
            processed = add_assertions(
                text, input_entities, llm_generator=llm_generator, use_llm=use_llm
            )

        for gt_e in gt_entities:
            if gt_e["type"] not in ASSERTION_TYPES:
                continue
            gt_set = set(gt_e.get("assertions", []) or [])
            pred_set = _predicted_flags_for_gt(gt_e, processed)
            for flag in ASSERTION_FLAGS:
                counters[flag].update(flag in gt_set, flag in pred_set)
            exact_match_total += 1
            if gt_set == pred_set:
                exact_match_correct += 1

    if n_missing_file:
        print(f"  CẢNH BÁO: thiếu entity thật cho {n_missing_file} file - đã bỏ qua.")
    for flag in ASSERTION_FLAGS:
        _print_counter(flag, counters[flag])
    exact_acc = exact_match_correct / exact_match_total if exact_match_total else float("nan")
    print(f"  Exact-match (cả 3 cờ đúng hết)/entity: {exact_match_correct}/{exact_match_total} = {exact_acc:.4f}")
    return counters, exact_acc


def main():
    if not os.path.isfile(GT_PATH) and not os.path.isdir(GT_PATH):
        print(f"LỖI: không tìm thấy '{GT_PATH}'.")
        return
    if not os.path.isdir(REAL_ENTITIES_DIR):
        print(f"LỖI: không tìm thấy '{REAL_ENTITIES_DIR}' - sửa REAL_ENTITIES_DIR ở đầu file.")
        return

    gt_files = _load_ground_truth(GT_PATH, INPUT_TEXT_DIR)
    real_entities = _load_real_entities(REAL_ENTITIES_DIR)
    print(f"Đã load {len(gt_files)} file ground truth, {len(real_entities)} file entity thật.")

    evaluate(gt_files, real_entities, "BASELINE (entity thật, luôn đoán rỗng)")
    evaluate(gt_files, real_entities, "RULE-ONLY (entity thật, Tầng 4a)", llm_generator=None, use_llm=False)

    if USE_LLM:
        from layer4_llm_assertions import _load_llm

        print("\nĐang load LLM (Tầng 4b)...")
        gen = _load_llm()
        print("Load xong.")
        evaluate(gt_files, real_entities, "RULE+LLM (entity thật, Tầng 4a+4b)", llm_generator=gen, use_llm=True)
    else:
        print("\nUSE_LLM=False - bỏ qua đo RULE+LLM (đổi USE_LLM=True nếu có GPU).")

    print(
        "\nSo kết quả này với layer4_eval_holdout.py (entity ground truth): nếu BASELINE "
        "ở đây (entity thật) đã THẤP hơn rõ so với BASELINE ground truth (67.9%) -> đúng "
        "là entity thật (NHẦM LOẠI/LỆCH RANH GIỚI) đang làm giảm khả năng match, khiến "
        "nhiều entity ground truth 'mất' luôn cơ hội được gán assertions dù rule/LLM đúng."
    )


if __name__ == "__main__":
    main()
