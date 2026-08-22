# -*- coding: utf-8 -*-
"""
TẦNG 2 - Kiểm tra CHẤT LƯỢNG NHÃN: phát hiện entity CHỒNG LẤN vị trí trong
cùng 1 file gán nhãn.

VÌ SAO CẦN FILE NÀY (lỗi thật đã phát hiện): khi soi lỗi TÊN_XÉT_NGHIỆM
trên HOLD_OUT_DIR (file 43.json), thấy 2 entity ground truth CÙNG bắt đầu
ở vị trí 628:
    'siêu âm tim'                     [628:639]
    'siêu âm tim gắng sức dobutamine' [628:659]
Đây là VI PHẠM bất biến bắt buộc của dự án (mỗi ký tự chỉ thuộc 1 khái
niệm - xem word_level_bio_from_entities trong layer2_finetune_phobert.py).
Khi 2 entity chồng lấn nhau trong data TRAIN, hàm word_level_bio_from_entities
sẽ để entity SAU (theo thứ tự trong list JSON) ghi đè entity TRƯỚC một cách
im lặng - tức là 1 trong 2 nhãn bị "biến mất" khỏi nhãn BIO thật dùng để
train, mà không có cảnh báo gì. Đây rất có thể là 1 nguồn gây nhiễu (model
học phải nhãn không nhất quán cho cùng 1 dạng cụm từ) góp phần vào lỗi
"lệch ranh giới"/"nhầm loại" đã thấy.

Script này CHỈ phát hiện + in ra, KHÔNG tự sửa (sửa boundary cần đọc lại
ngữ cảnh câu gốc để biết ý định đúng là gì - nên để người kiểm tra tay).

Chạy: python3 layer2_audit_label_overlaps.py
"""

import json
import os

# Sửa các đường dẫn này trước khi chạy trên Colab. Có thể liệt kê nhiều thư
# mục cùng lúc (vd cả MERGED_DIR lẫn HOLD_OUT_DIR) để quét toàn bộ dữ liệu
# đã gán nhãn, không riêng gì 1 tập.
CHECK_DIRS = [
    "/content/drive/MyDrive/btc/claude_labeled_merged",
    "/content/drive/MyDrive/btc/claude_labeled_100_holdout_test",
]


def _overlaps(a_s, a_e, b_s, b_e):
    return a_s < b_e and b_s < a_e


def find_overlaps_in_file(data):
    """Trả về list cặp (entity_i, entity_j) có vị trí chồng lấn (i < j theo
    thứ tự xuất hiện trong list entities gốc)."""
    entities = data.get("entities") or []
    pairs = []
    for i in range(len(entities)):
        si, ei = entities[i]["position"]
        for j in range(i + 1, len(entities)):
            sj, ej = entities[j]["position"]
            if _overlaps(si, ei, sj, ej):
                pairs.append((entities[i], entities[j]))
    return pairs


def main():
    total_files, total_pairs = 0, 0
    for check_dir in CHECK_DIRS:
        if not os.path.isdir(check_dir):
            print(f"CẢNH BÁO: không tìm thấy '{check_dir}' - bỏ qua thư mục này.")
            continue
        print(f"\n--- Quét {check_dir} ---")
        for fname in sorted(os.listdir(check_dir)):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(check_dir, fname)
            try:
                data = json.load(open(path, encoding="utf-8"))
            except Exception as ex:
                print(f"  {fname}: LỖI đọc file ({ex}) - bỏ qua.")
                continue
            total_files += 1
            pairs = find_overlaps_in_file(data)
            if not pairs:
                continue
            total_pairs += len(pairs)
            print(f"\n  === {fname}: {len(pairs)} cặp entity chồng lấn ===")
            for e1, e2 in pairs:
                s1, e1_end = e1["position"]
                s2, e2_end = e2["position"]
                print(
                    f"    - {e1['type']} '{e1['text']}' [{s1}:{e1_end}]  <->  "
                    f"{e2['type']} '{e2['text']}' [{s2}:{e2_end}]"
                )

    print(f"\n=== TỔNG KẾT: quét {total_files} file, phát hiện {total_pairs} cặp entity chồng lấn ===")
    if total_pairs:
        print(
            "-> Cần vào tay từng cặp trên, xem lại câu gốc quyết định giữ entity nào/"
            "sửa boundary thế nào cho đúng ý định gán nhãn ban đầu, rồi cập nhật lại "
            "file JSON tương ứng trước khi train lại."
        )
    else:
        print("-> Không phát hiện chồng lấn nào trong các thư mục đã quét.")


if __name__ == "__main__":
    main()
