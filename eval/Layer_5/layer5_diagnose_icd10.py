# -*- coding: utf-8 -*-
"""
SOI CHI TIẾT từng entity CHẨN_ĐOÁN trên 15 file GT holdout: so sánh GT vs
candidate_pool (fuzzy+embedding, TRƯỚC khi LLM chọn) vs kết quả CUỐI (sau
LLM). Mục đích: phân biệt 2 loại lỗi hoàn toàn khác nhau, cần fix khác nhau:

  (a) LỖI RETRIEVAL (recall) - mã ĐÚNG không hề xuất hiện trong candidate_
      pool ngay từ đầu -> KHÔNG cách nào LLM chọn đúng được, dù LLM "biết"
      đáp án (ca N39.0 kháng thuốc đã gặp là ví dụ) - cần tăng FUZZY_TOP_K/
      EMBEDDING_TOP_K, cải thiện fuzzy/embedding, hoặc xử lý từ khoá đặc
      biệt ("kháng thuốc", "tái phát"...).
  (b) LỖI CHỌN LỌC (selection) - mã ĐÚNG CÓ trong pool nhưng LLM không chọn
      (chọn nhầm mã khác trong pool, hoặc chọn rỗng dù có mã đúng sẵn) -
      cần cải thiện prompt/logic chọn, không phải retrieval.

Chạy SAU KHI đã có icd10_table/embedding_model/embeddings/llm_call trong
session (y hệt layer5_eval_on_holdout.py) - gọi diagnose(...) thay vì
run_eval(...).
"""

import json
import os

from layer5_chandoan_icd10 import add_icd10_candidates, get_candidate_pool

GT_DIR = "/content/drive/MyDrive/btc/layer5_holdout_ground_truth"


def diagnose(icd10_table, embedding_model=None, embeddings=None, llm_call=None):
    if not os.path.isdir(GT_DIR):
        print(f"LỖI: không tìm thấy '{GT_DIR}'.")
        return

    n_retrieval_fail = 0  # mã đúng không có trong pool
    n_selection_fail = 0  # mã đúng có trong pool nhưng không được chọn
    n_correct = 0
    n_gt_multi_partial = 0  # GT có >1 mã, chỉ chọn đúng 1 phần

    for fname in sorted(os.listdir(GT_DIR)):
        if not fname.endswith(".json"):
            continue
        gt_entities = json.load(open(os.path.join(GT_DIR, fname), encoding="utf-8"))
        cd_entities = [e for e in gt_entities if e["type"] == "CHẨN_ĐOÁN"]
        if not cd_entities:
            continue

        seen_text = set()
        for e in cd_entities:
            if e["text"] in seen_text:
                continue  # đã in cho lần xuất hiện đầu, bỏ qua lặp lại trong cùng file
            seen_text.add(e["text"])

            gt_codes = set(e.get("candidates") or [])
            pool = get_candidate_pool(e["text"], icd10_table, embedding_model=embedding_model, embeddings=embeddings)
            pool_codes = {c["code"] for c in pool}

            in_pool = gt_codes & pool_codes
            missing_from_pool = gt_codes - pool_codes

            pred_entities = add_icd10_candidates(
                [{"text": e["text"], "type": "CHẨN_ĐOÁN", "position": [0, 1], "assertions": []}],
                icd10_table,
                embedding_model=embedding_model,
                embeddings=embeddings,
                llm_call=llm_call,
            )
            pred_codes = set(pred_entities[0].get("candidates") or [])

            status = "OK" if gt_codes == pred_codes else ("ĐÚNG 1 PHẦN" if gt_codes & pred_codes else "SAI HẾT")
            if gt_codes == pred_codes:
                n_correct += 1
            elif missing_from_pool:
                n_retrieval_fail += 1
            else:
                n_selection_fail += 1
            if len(gt_codes) > 1 and gt_codes != pred_codes:
                n_gt_multi_partial += 1

            print(f"[{fname}] '{e['text']}'")
            print(f"    GT           : {sorted(gt_codes)}")
            print(f"    PRED (cuối)  : {sorted(pred_codes)}")
            if missing_from_pool:
                print(f"    !! MÃ GT KHÔNG CÓ TRONG POOL (lỗi retrieval): {sorted(missing_from_pool)}")
            print(f"    -> {status}\n")

    print("=" * 60)
    print(f"Đúng hoàn toàn       : {n_correct}")
    print(f"Lỗi RETRIEVAL (mã đúng không có trong pool): {n_retrieval_fail}")
    print(f"Lỗi SELECTION (mã đúng có trong pool nhưng không chọn): {n_selection_fail}")
    print(f"(trong đó GT có >1 mã, chỉ đúng 1 phần: {n_gt_multi_partial})")


if __name__ == "__main__":
    print(__doc__)
