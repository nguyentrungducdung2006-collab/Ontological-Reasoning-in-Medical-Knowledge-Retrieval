# -*- coding: utf-8 -*-
"""
ĐO candidates_score LOCAL trên 15 file HOLD_OUT (không cần nộp bài thật).

Dùng bộ ground truth candidates TỰ DỰNG (15 file, GT_HOLDOUT_DIR - xem file
layer5_holdout_ground_truth.zip đi kèm) - GT ICD-10 do Claude tra thủ công
bằng kiến thức lâm sàng chuẩn WHO ICD-10 (Việt Nam dùng theo QĐ 4469/QĐ-BYT,
cùng hệ mã), GT RxNorm tra trực tiếp qua API RxNav thật (khách quan hơn vì
RxNorm là danh mục chính thức, ít mơ hồ). ĐÂY LÀ GT "BEST-EFFORT" TỰ DỰNG,
KHÔNG PHẢI đáp án chính thức của BTC - dùng để phát hiện regression/cải
thiện NHANH giữa các lần sửa code, không thay thế hoàn toàn điểm nộp bài
thật (vẫn nên nộp thật định kỳ để xác nhận).

CÁCH DÙNG:
  1. Giải nén layer5_holdout_ground_truth.zip vào Drive, sửa GT_DIR bên dưới
     trỏ tới thư mục đó (15 file .json, mỗi file là list entity CÓ SẴN field
     "candidates" - đây là ĐÁP ÁN, không phải input).
  2. Chạy script này SAU KHI đã load icd10_table/embedding_model/embeddings/
     rxnorm_cache/llm_call ở notebook Tầng 5 (reuse biến đã có, xem cell ví
     dụ ở __main__ bên dưới) - script sẽ:
       a. Đọc entity từ GT_DIR nhưng XOÁ field "candidates" trước khi đưa
          vào add_rxnorm_candidates/add_icd10_candidates (không để lộ đáp
          án cho chính pipeline đang được đo).
       b. Chạy Tầng 5 hiện tại (đúng code/ngưỡng/scorer đang có trong
          layer5_thuoc_rxnorm.py, layer5_chandoan_icd10.py) để tạo
          prediction.
       c. Gọi layer5_score_candidates.score_candidates() so prediction vừa
          tạo với GT_DIR - in ra candidates_score LOCAL ngay lập tức.

  Sửa code Tầng 5 xong -> chạy lại DUY NHẤT script này (không cần nộp bài
  thật) -> thấy ngay candidates_score có tăng hay không.
"""

import copy
import json
import os

from layer5_thuoc_rxnorm import add_rxnorm_candidates, load_cache
from layer5_chandoan_icd10 import add_icd10_candidates
from layer5_score_candidates import score_candidates

GT_DIR = "/content/drive/MyDrive/btc/layer5_holdout_ground_truth"
PRED_DIR = "/content/drive/MyDrive/btc/layer5_holdout_prediction"  # tự tạo, ghi đè mỗi lần chạy


def run_eval(icd10_table, embedding_model=None, embeddings=None, llm_call=None, rxnorm_cache=None):
    if rxnorm_cache is None:
        rxnorm_cache = {}

    if not os.path.isdir(GT_DIR):
        print(f"LỖI: không tìm thấy '{GT_DIR}' - giải nén layer5_holdout_ground_truth.zip vào đây trước.")
        return None

    os.makedirs(PRED_DIR, exist_ok=True)
    gt_files = sorted(f for f in os.listdir(GT_DIR) if f.endswith(".json"))
    print(f"Chạy Tầng 5 trên {len(gt_files)} file GT holdout...")

    for fname in gt_files:
        gt_entities = json.load(open(os.path.join(GT_DIR, fname), encoding="utf-8"))
        # XOÁ candidates (đáp án) trước khi đưa vào pipeline - chỉ giữ lại
        # text/type/position/assertions làm input, y hệt input thật.
        input_entities = []
        for e in gt_entities:
            e2 = copy.deepcopy(e)
            e2.pop("candidates", None)
            input_entities.append(e2)

        pred_entities = add_rxnorm_candidates(input_entities, cache=rxnorm_cache)
        pred_entities = add_icd10_candidates(
            pred_entities, icd10_table, embedding_model=embedding_model, embeddings=embeddings, llm_call=llm_call
        )

        with open(os.path.join(PRED_DIR, fname), "w", encoding="utf-8") as f:
            json.dump(pred_entities, f, ensure_ascii=False, indent=2)

    print(f"\nXong - prediction ghi tại {PRED_DIR}. Chấm điểm:")
    score, detail = score_candidates(GT_DIR, PRED_DIR, verbose=True)
    return score, detail


if __name__ == "__main__":
    print(__doc__)
    print(
        "Chạy trực tiếp file này KHÔNG đủ - cần gọi run_eval(icd10_table, embedding_model, "
        "embeddings, llm_call, rxnorm_cache) từ notebook Colab (nơi đã load sẵn các biến này). "
        "Ví dụ trong notebook:\n\n"
        "  import layer5_run, layer5_eval_on_holdout\n"
        "  # (giả sử đã chạy layer5_run.main() ít nhất 1 lần nên icd10_table/embedding đã cache)\n"
        "  icd10_table = layer5_chandoan_icd10.load_icd10_table(cache_path=layer5_run.ICD10_TABLE_CACHE_PATH)\n"
        "  embedding_model, embeddings = layer5_chandoan_icd10.build_embedding_index(\n"
        "      icd10_table, cache_path=layer5_run.ICD10_EMBEDDING_CACHE_PATH)\n"
        "  # llm_call: copy đúng đoạn tạo llm_call trong layer5_run.main() nếu muốn đo có LLM\n"
        "  rxnorm_cache = layer5_thuoc_rxnorm.load_cache(layer5_run.RXNORM_CACHE_PATH)\n"
        "  layer5_eval_on_holdout.run_eval(icd10_table, embedding_model, embeddings, llm_call, rxnorm_cache)\n"
    )
