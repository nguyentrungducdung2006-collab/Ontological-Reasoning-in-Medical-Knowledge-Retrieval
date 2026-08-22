# -*- coding: utf-8 -*-
"""
KIỂM TRA RIÊNG cho lỗi overlap-chunk vừa sửa ở layer2_export_phobert.py -
bắt CẢ loại "trùng lặp biên mờ" mà layer6_validate_submission.py (chỉ so
CHÍNH XÁC type+position) không bắt được: 2 entity CÙNG TYPE có span CHỒNG
LẤN (không nhất thiết giống hệt nhau) trong CÙNG 1 file - dấu hiệu 2 chunk
khác nhau cùng dự đoán ra 1 khái niệm với ranh giới hơi khác nhau.

Chạy NGAY SAU Tầng 2 (model1_output_phobert), TRƯỚC khi qua Tầng 3/4/5 -
để biết sớm fix có hiệu quả hay không mà không cần chạy hết cả chuỗi.

Chạy: python3 layer2_check_chunk_overlap_bug.py <ENTITIES_DIR>
"""

import json
import os
import sys


def find_overlaps_in_file(entities):
    """Trả về list các CẶP entity cùng type có span chồng lấn (không phải
    identical - identical đã có layer6 bắt riêng)."""
    by_type = {}
    for e in entities:
        pos = e.get("position")
        if not pos:
            continue
        by_type.setdefault(e.get("type"), []).append(e)

    pairs = []
    for etype, ents in by_type.items():
        ents_sorted = sorted(ents, key=lambda e: e["position"][0])
        for i in range(len(ents_sorted) - 1):
            a, b = ents_sorted[i], ents_sorted[i + 1]
            a_s, a_e = a["position"]
            b_s, b_e = b["position"]
            if a_s == b_s and a_e == b_e:
                continue  # trùng lặp CHÍNH XÁC - đã có layer6 xử lý riêng
            if b_s < a_e:  # chồng lấn thật (không chỉ liền kề)
                pairs.append((a, b))
    return pairs


def check_directory(entities_dir):
    json_files = sorted(f for f in os.listdir(entities_dir) if f.endswith(".json"))
    total_pairs = 0
    n_files_affected = 0

    for fname in json_files:
        entities = json.load(open(os.path.join(entities_dir, fname), encoding="utf-8"))
        pairs = find_overlaps_in_file(entities)
        if pairs:
            n_files_affected += 1
            total_pairs += len(pairs)
            print(f"[{fname}]")
            for a, b in pairs:
                print(f"    {a['type']} '{a['text']}' {a['position']}  CHỒNG LẤN  '{b['text']}' {b['position']}")

    print(f"\nĐã kiểm tra {len(json_files)} file.")
    print(f"Số file có trùng lặp biên mờ (cùng type, span chồng lấn nhưng không giống hệt): {n_files_affected}")
    print(f"Tổng số cặp: {total_pairs}")
    if total_pairs == 0:
        print("=> KHÔNG phát hiện trùng lặp biên mờ nào - fix overlap-chunk có vẻ hiệu quả.")
    else:
        print("=> VẪN CÒN trùng lặp biên mờ - cần xem lại thêm (không phải lỗi cũ đã sửa, có thể là nguyên nhân khác).")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check_directory(sys.argv[1])
    else:
        # Demo offline nhỏ.
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            entities = [
                {"text": "doxycyclin", "type": "THUỐC", "position": [2507, 2517]},
                {"text": "doxycyclinebactrim", "type": "THUỐC", "position": [2507, 2525]},  # chồng lấn với cái trên
                {"text": "aspirin", "type": "THUỐC", "position": [100, 107]},  # không chồng lấn ai
            ]
            json.dump(entities, open(os.path.join(d, "demo.json"), "w", encoding="utf-8"), ensure_ascii=False)
            check_directory(d)
