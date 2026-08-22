# -*- coding: utf-8 -*-
"""
TẦNG 4 - ĐO CHẤT LƯỢNG assertions (isNegated/isFamily/isHistorical) trên
15 file ground truth đã gán nhãn tay (claude_labeled_100_holdout_test_with_
assertions.zip), CÔ LẬP hẳn khỏi vấn đề entity detection: dùng THẲNG entity
+ vị trí THẬT (ground truth), chỉ đo xem Tầng 4 (rule, và rule+LLM nếu có)
đoán ĐÚNG/SAI 3 cờ assertions tới đâu - không lẫn lỗi "entity sai vị trí/
loại" của Tầng 2 vào phép đo này.

LÝ DO VIẾT FILE NÀY: sau khi nộp bài thật với Tầng 4 bật (USE_LLM=True,
dùng entity từ phobert-base - đã loại trừ nghi vấn phobert-large), điểm
J_assertion GIẢM so với trước khi có Tầng 4. Cần đo xem lỗi nằm ở:
  (a) Rule (Tầng 4a) tự nó đã sai/over-trigger, HAY
  (b) Rule ổn nhưng Tầng 4b (LLM) ghi đè sai lên các ca rule đã đúng/không
      chắc.
Baseline "luôn đoán rỗng" (không cờ nào bật) được đo song song - đúng nghi
ngờ ban đầu của bạn ("giảm so với lúc chưa đánh") có thể vì đa số entity
thật KHÔNG có cờ nào bật, nên 1 hệ thống hay đoán "có" (dù đúng 1 phần) có
thể thua ngay baseline "không đoán gì" nếu tỉ lệ false positive cao.

CÁCH DÙNG:
  - Mặc định USE_LLM=False -> CHỈ đo Tầng 4a (rule), chạy được ngay không
    cần GPU. Chạy bước này TRƯỚC để biết rule có phải nguồn gốc vấn đề
    không.
  - Đổi USE_LLM=True (cần GPU + đã load model qua layer4_llm_assertions.
    _load_llm()) để đo thêm rule+LLM, so sánh xem LLM cải thiện hay làm
    xấu đi so với rule-only.

Cần: layer1_preprocess.py, layer4_rule_assertions.py, layer4_pipeline.py
(+ layer4_llm_assertions.py nếu USE_LLM=True) cùng thư mục, và file zip
ground truth (mặc định tìm trong thư mục hiện tại).

Chạy: python3 layer4_eval_holdout.py
"""

import json
import os
import zipfile

from layer4_pipeline import add_assertions
from layer4_rule_assertions import ASSERTION_TYPES

# Có thể trỏ tới FILE .zip HOẶC THƯ MỤC đã giải nén (script tự nhận diện
# ở _load_ground_truth() bên dưới) - tránh lỗi thật đã gặp: trỏ nhầm vào
# thư mục đã giải nén trong khi code cũ chỉ đọc được .zip.
GT_ZIP_PATH = "claude_labeled_100_holdout_test_with_assertions.zip"
# THƯ MỤC chứa văn bản GỐC (mỗi file "<tên>.txt") - CẦN vì ground truth thật
# (claude_labeled_100_holdout_test) chỉ là LIST entity {"text","type",
# "position","assertions",...} giống mọi chỗ khác trong dự án, KHÔNG có
# field "text" cấp document - phải đọc text gốc riêng từ đây để add_
# assertions() hoạt động đúng (cần cả văn bản để tách clause/xác định phủ
# định). Dùng lại đúng thư mục INPUT_TEXT_DIR đã dùng ở layer4_run.py.
INPUT_TEXT_DIR = "/content/drive/MyDrive/btc/input"
USE_LLM = False  # đổi True nếu đã có GPU + muốn đo thêm rule+LLM

ASSERTION_FLAGS = ["isNegated", "isFamily", "isHistorical"]


def _read_text(input_text_dir, fname):
    txt_path = os.path.join(input_text_dir, fname.replace(".json", ".txt"))
    if not os.path.isfile(txt_path):
        raise FileNotFoundError(
            f"Không tìm thấy văn bản gốc '{txt_path}' - kiểm tra lại INPUT_TEXT_DIR "
            f"(hiện đang trỏ tới '{input_text_dir}')."
        )
    with open(txt_path, encoding="utf-8") as f:
        return f.read()


def _load_ground_truth(path, input_text_dir=INPUT_TEXT_DIR):
    """Trả về list (fname, text, entities) - entities giữ nguyên field
    "assertions" (list tên cờ) làm ground truth để so sánh.

    LƯU Ý FORMAT THẬT (đã sửa - bản cũ giả định sai): mỗi file ground truth
    là 1 LIST entity trực tiếp (giống MỌI chỗ khác trong dự án - vd output
    layer2/layer5), KHÔNG phải dict {"text":..., "entities":[...]}. Văn bản
    gốc (document text) phải đọc riêng từ INPUT_TEXT_DIR/<tên>.txt.

    Chấp nhận CẢ 2 dạng cho `path`:
      - file .zip (claude_labeled_100_holdout_test_with_assertions.zip gốc)
      - thư mục đã giải nén sẵn (chứa các file <tên>.json trực tiếp bên
        trong) - tự nhận diện qua os.path.isdir()."""
    out = []
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(path, name), encoding="utf-8") as f:
                entities = json.load(f)
            text = _read_text(input_text_dir, name)
            out.append((name, text, entities))
        return out

    with zipfile.ZipFile(path) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".json"):
                continue
            with zf.open(name) as f:
                entities = json.load(f)
            base_name = os.path.basename(name)
            text = _read_text(input_text_dir, base_name)
            out.append((base_name, text, entities))
    return out


def _strip_assertions(entities):
    """Bản entity đưa vào add_assertions() - PHẢI xoá field 'assertions' có
    sẵn (đó là ground truth, không phải input thật) để mô phỏng đúng đầu
    vào thật sự (entity từ Tầng 2, chưa có assertions)."""
    out = []
    for e in entities:
        e2 = {k: v for k, v in e.items() if k != "assertions"}
        out.append(e2)
    return out


def _gt_flags(entity):
    """Ground truth: list tên cờ -> set để so sánh nhanh."""
    return set(entity.get("assertions", []) or [])


def _pred_flags(entity):
    return set(entity.get("assertions", []) or [])


class _Counter:
    def __init__(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(self, gt_bool, pred_bool):
        if gt_bool and pred_bool:
            self.tp += 1
        elif not gt_bool and pred_bool:
            self.fp += 1
        elif gt_bool and not pred_bool:
            self.fn += 1
        else:
            self.tn += 1

    def precision(self):
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else float("nan")

    def recall(self):
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else float("nan")

    def f1(self):
        p, r = self.precision(), self.recall()
        if p != p or r != r or (p + r) == 0:  # nan check hoặc cả 2 = 0
            return float("nan")
        return 2 * p * r / (p + r)

    def accuracy(self):
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / total if total else float("nan")


def _print_counter(label, c):
    print(
        f"  {label:12s}: TP={c.tp:4d} FP={c.fp:4d} FN={c.fn:4d} TN={c.tn:4d} | "
        f"P={c.precision():.4f} R={c.recall():.4f} F1={c.f1():.4f} Acc={c.accuracy():.4f}"
    )


def evaluate(files, mode_name, llm_generator=None, use_llm=False):
    """mode_name: nhãn hiển thị (vd 'BASELINE (luôn đoán rỗng)', 'RULE-ONLY
    (Tầng 4a)', 'RULE+LLM (Tầng 4a+4b)')."""
    print(f"\n=== {mode_name} ===")
    counters = {flag: _Counter() for flag in ASSERTION_FLAGS}
    exact_match_correct = 0
    exact_match_total = 0

    for fname, text, gt_entities in files:
        input_entities = _strip_assertions(gt_entities)

        if mode_name.startswith("BASELINE"):
            pred_entities = [dict(e) for e in input_entities]
            for e in pred_entities:
                if e["type"] in ASSERTION_TYPES:
                    e["assertions"] = []
        else:
            pred_entities = add_assertions(
                text, input_entities, llm_generator=llm_generator, use_llm=use_llm
            )

        for gt_e, pred_e in zip(gt_entities, pred_entities):
            if gt_e["type"] not in ASSERTION_TYPES:
                continue
            gt_set = _gt_flags(gt_e)
            pred_set = _pred_flags(pred_e)
            for flag in ASSERTION_FLAGS:
                counters[flag].update(flag in gt_set, flag in pred_set)
            exact_match_total += 1
            if gt_set == pred_set:
                exact_match_correct += 1

    for flag in ASSERTION_FLAGS:
        _print_counter(flag, counters[flag])
    exact_acc = exact_match_correct / exact_match_total if exact_match_total else float("nan")
    print(f"  Exact-match (cả 3 cờ đúng hết)/entity: {exact_match_correct}/{exact_match_total} = {exact_acc:.4f}")
    return counters, exact_acc


def main():
    if not os.path.isfile(GT_ZIP_PATH) and not os.path.isdir(GT_ZIP_PATH):
        print(f"LỖI: không tìm thấy '{GT_ZIP_PATH}' (kiểm tra cả file .zip lẫn thư mục).")
        return
    if not os.path.isdir(INPUT_TEXT_DIR):
        print(f"LỖI: không tìm thấy '{INPUT_TEXT_DIR}' - sửa INPUT_TEXT_DIR ở đầu file.")
        return

    files = _load_ground_truth(GT_ZIP_PATH, INPUT_TEXT_DIR)
    n_entities = sum(
        1 for _f, _t, ents in files for e in ents if e["type"] in ASSERTION_TYPES
    )
    print(f"Đã load {len(files)} file, {n_entities} entity thuộc {sorted(ASSERTION_TYPES)}.")

    evaluate(files, "BASELINE (luôn đoán rỗng - không cờ nào bật)")
    evaluate(files, "RULE-ONLY (Tầng 4a)", llm_generator=None, use_llm=False)

    if USE_LLM:
        from layer4_llm_assertions import _load_llm

        print("\nĐang load LLM (Tầng 4b)...")
        gen = _load_llm()
        print("Load xong.")
        evaluate(files, "RULE+LLM (Tầng 4a+4b)", llm_generator=gen, use_llm=True)
    else:
        print("\nUSE_LLM=False - bỏ qua đo RULE+LLM (đổi USE_LLM=True nếu có GPU để đo thêm).")

    print(
        "\nSo sánh 3 dòng trên: nếu RULE-ONLY đã tệ hơn BASELINE -> lỗi nằm ở "
        "rule (Tầng 4a) tự nó over-trigger false positive. Nếu RULE-ONLY ổn "
        "nhưng RULE+LLM tệ hơn cả 2 -> lỗi nằm ở Tầng 4b (LLM) ghi đè sai."
    )


if __name__ == "__main__":
    main()
