# -*- coding: utf-8 -*-
"""
CHẤM ĐIỂM LOCAL cho candidates_score - đúng công thức chính thức BTC:

  candidates_score = sum_k [ J(k) * (len(ground_truth(k)) + 1) ]
                      -------------------------------------------
                      sum_k (len(ground_truth(k)) + 1)

  (tổng lấy trên MỌI entity candidate-bearing k = mọi entity THUỐC/CHẨN_
  ĐOÁN trong TOÀN BỘ tập test, KHÔNG phải trung bình theo file - entity
  có nhiều mã ground truth được tính trọng số nặng hơn.)

  J(k) = 1   nếu len(ground_truth(k))==0 và len(prediction(k))==0
  J(k) = 0   nếu len(ground_truth(k))==0 và len(prediction(k))!=0
  J(k) = |gt ∩ pred| / |gt ∪ pred|   trong các trường hợp còn lại

QUY ƯỚC GHÉP ENTITY GT<->PREDICTION: so khớp theo (type, position) - một
entity dự đoán được coi là "khớp với" 1 entity ground truth nếu cùng
type và cùng khoảng position (start,end) CHÍNH XÁC. Nếu bạn cần so khớp
lỏng hơn (overlap thay vì exact), sửa hàm `_match_key`.

LƯU Ý (đúng note của đề bài): nếu Tầng 2 (NER) đoán SAI LOẠI entity (vd
đoán CHẨN_ĐOÁN nhưng GT là TRIỆU_CHỨNG) thì bị tính 2 lần 0 điểm (1 lần
"dự đoán thừa" ở loại sai, 1 lần "bỏ sót" ở loại đúng) - script này tính
đúng điều đó vì so khớp theo (type, position): 1 predicted entity ở SAI
type sẽ không match được GT entity đúng type ở cùng vị trí -> mỗi bên
tính riêng, đều ra J=0 (giả sử scope đủ rộng để bao gồm entity không
match nào, xem `EntitiesOnlyExactPositionMatch` bên dưới).

Chạy: python3 layer5_score_candidates.py <GT_DIR> <PRED_DIR>
  - Mỗi file "<tên>.json" ở GT_DIR/PRED_DIR là 1 sample, chứa list entity
    {"type","position":[start,end],"candidates":[...]} (candidates chỉ
    có ở THUỐC/CHẨN_ĐOÁN, field khác bỏ qua khi tính).
"""

import json
import os
import sys

CANDIDATE_TYPES = {"THUỐC", "CHẨN_ĐOÁN"}


def _match_key(entity):
    """Khoá ghép GT<->prediction: (type, start, end) - so khớp CHÍNH XÁC
    theo type + vị trí. Đổi ở đây nếu muốn so khớp overlap thay vì exact."""
    pos = entity.get("position") or [None, None]
    return (entity.get("type"), pos[0], pos[1])


def _jaccard(gt_set, pred_set):
    if len(gt_set) == 0 and len(pred_set) == 0:
        return 1.0
    if len(gt_set) == 0 and len(pred_set) != 0:
        return 0.0
    union = gt_set | pred_set
    inter = gt_set & pred_set
    if not union:
        return 1.0
    return len(inter) / len(union)


def load_entities(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def score_candidates(gt_dir, pred_dir, verbose=True):
    """Trả về (candidates_score, chi_tiết). Duyệt mọi file .json có trong
    CẢ HAI thư mục (file chỉ có ở 1 bên bị báo cảnh báo, bỏ qua)."""
    gt_files = {f for f in os.listdir(gt_dir) if f.endswith(".json")}
    pred_files = {f for f in os.listdir(pred_dir) if f.endswith(".json")}
    common = sorted(gt_files & pred_files)
    missing_pred = gt_files - pred_files
    missing_gt = pred_files - gt_files
    if missing_pred:
        print(f"CẢNH BÁO: {len(missing_pred)} file có GT nhưng thiếu prediction: {sorted(missing_pred)[:5]}...")
    if missing_gt:
        print(f"CẢNH BÁO: {len(missing_gt)} file có prediction nhưng thiếu GT: {sorted(missing_gt)[:5]}...")

    numerator = 0.0
    denominator = 0.0
    n_entities = 0
    n_gt_empty = 0
    n_matched = 0
    n_gt_only = 0  # entity có trong GT nhưng prediction không có entity khớp vị trí (BỎ SÓT)
    n_pred_only = 0  # entity có trong prediction nhưng GT không có (DỰ ĐOÁN THỪA)
    per_type = {}

    for fname in common:
        gt_entities = [e for e in load_entities(os.path.join(gt_dir, fname)) if e.get("type") in CANDIDATE_TYPES]
        pred_entities = [e for e in load_entities(os.path.join(pred_dir, fname)) if e.get("type") in CANDIDATE_TYPES]

        gt_by_key = {_match_key(e): e for e in gt_entities}
        pred_by_key = {_match_key(e): e for e in pred_entities}

        all_keys = set(gt_by_key) | set(pred_by_key)
        for key in all_keys:
            gt_ent = gt_by_key.get(key)
            pred_ent = pred_by_key.get(key)
            gt_codes = set(gt_ent.get("candidates") or []) if gt_ent else set()
            pred_codes = set(pred_ent.get("candidates") or []) if pred_ent else set()

            if gt_ent is None:
                n_pred_only += 1
            elif pred_ent is None:
                n_gt_only += 1
            else:
                n_matched += 1

            weight = len(gt_codes) + 1
            j = _jaccard(gt_codes, pred_codes)
            numerator += j * weight
            denominator += weight
            n_entities += 1
            if len(gt_codes) == 0:
                n_gt_empty += 1

            t = key[0]
            bucket = per_type.setdefault(t, {"num": 0.0, "den": 0.0, "n": 0})
            bucket["num"] += j * weight
            bucket["den"] += weight
            bucket["n"] += 1

    candidates_score = numerator / denominator if denominator else 0.0

    if verbose:
        print(f"\nSố file chấm: {len(common)}")
        print(f"Tổng entity candidate-bearing (GT ∪ prediction theo (type,position)): {n_entities}")
        print(f"  - khớp vị trí cả 2 bên: {n_matched}")
        print(f"  - chỉ có ở GT (BỎ SÓT entity): {n_gt_only}")
        print(f"  - chỉ có ở prediction (DỰ ĐOÁN THỪA entity): {n_pred_only}")
        print(f"  - GT rỗng (không có mã đúng nào): {n_gt_empty}")
        print("\nTheo từng loại:")
        for t, b in per_type.items():
            s = b["num"] / b["den"] if b["den"] else 0.0
            print(f"  {t}: score={s:.4f}  (n={b['n']})")
        print(f"\n=> candidates_score = {candidates_score:.4f}")

    return candidates_score, {
        "n_entities": n_entities,
        "n_matched": n_matched,
        "n_gt_only": n_gt_only,
        "n_pred_only": n_pred_only,
        "n_gt_empty": n_gt_empty,
        "per_type": per_type,
    }


if __name__ == "__main__":
    if len(sys.argv) == 3:
        gt_dir, pred_dir = sys.argv[1], sys.argv[2]
        score_candidates(gt_dir, pred_dir)
    else:
        # Demo offline nhỏ, không cần file thật - kiểm tra logic đúng.
        import tempfile

        with tempfile.TemporaryDirectory() as gt_dir, tempfile.TemporaryDirectory() as pred_dir:
            gt_data = [
                {"type": "THUỐC", "position": [0, 10], "candidates": ["161"]},
                {"type": "CHẨN_ĐOÁN", "position": [20, 30], "candidates": ["E11", "E11.9"]},
                {"type": "CHẨN_ĐOÁN", "position": [40, 50], "candidates": []},  # GT rỗng
            ]
            pred_data = [
                {"type": "THUỐC", "position": [0, 10], "candidates": ["161"]},  # đúng hết -> J=1
                {"type": "CHẨN_ĐOÁN", "position": [20, 30], "candidates": ["E11"]},  # đúng 1/2 -> J=0.5
                {"type": "CHẨN_ĐOÁN", "position": [40, 50], "candidates": ["Z99"]},  # đoán bậy khi GT rỗng -> J=0
            ]
            json.dump(gt_data, open(os.path.join(gt_dir, "demo.json"), "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(pred_data, open(os.path.join(pred_dir, "demo.json"), "w", encoding="utf-8"), ensure_ascii=False)

            print("--- Demo test (kỳ vọng: weight=[2,3,1], J=[1,0.5,0] -> score=(2*1+3*0.5+1*0)/(2+3+1)=3.5/6=0.5833) ---")
            score, _ = score_candidates(gt_dir, pred_dir)
            assert abs(score - 3.5 / 6) < 1e-6, f"SAI CÔNG THỨC! score={score}"
            print("OK - công thức khớp kỳ vọng.")
