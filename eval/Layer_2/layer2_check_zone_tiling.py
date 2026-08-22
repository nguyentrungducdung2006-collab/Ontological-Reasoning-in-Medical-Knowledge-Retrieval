# -*- coding: utf-8 -*-
"""
KIỂM TRA THUẦN TOÁN HỌC (không cần model/GPU) cho assign_core_zones() ở
layer2_export_phobert.py - chạy được TRƯỚC khi infer PhoBERT, xong trong
vài giây trên toàn bộ 100 file.

KHÁC với layer6_validate_submission.py và layer2_check_chunk_overlap_bug.py
(chỉ bắt được TRÙNG LẶP/CHỒNG LẤN entity sau khi đã infer xong): script này
kiểm tra trực tiếp việc CHIA VÙNG LÕI (core zone) có phủ hết văn bản, không
để lọt KHOẢNG TRỐNG (gap) nào hay không - đây là loại lỗi 2 script kia
KHÔNG bắt được (khoảng trống nghĩa là 1 đoạn văn bản không chunk nào chịu
trách nhiệm dự đoán -> entity nằm trong đó bị BỎ SÓT hoàn toàn, không phải
trùng lặp nên 2 script kia không thấy gì bất thường).

Chạy: python3 layer2_check_zone_tiling.py <INPUT_TEXT_DIR>
"""

import os
import sys

from layer2_export_phobert import assign_core_zones, chunk_document_overlap


def check_file(text):
    n = len(text)
    if n == 0:
        return []
    chunks = chunk_document_overlap(text)
    zones = assign_core_zones(chunks)
    problems = []
    if zones[0][0] != 0:
        problems.append(f"zone đầu không bắt đầu từ 0 (từ {zones[0][0]})")
    if zones[-1][1] != n:
        problems.append(f"zone cuối không phủ hết văn bản (đến {zones[-1][1]}, cần {n})")
    for i in range(len(zones) - 1):
        if zones[i][1] < zones[i + 1][0]:
            problems.append(f"KHOẢNG TRỐNG giữa chunk {i}/{i + 1}: [{zones[i][1]},{zones[i + 1][0]})")
        elif zones[i][1] > zones[i + 1][0]:
            problems.append(f"CHỒNG LẤN giữa chunk {i}/{i + 1}: [{zones[i + 1][0]},{zones[i][1]})")
    return problems


def check_directory(input_text_dir):
    files = sorted(f for f in os.listdir(input_text_dir) if f.endswith(".txt"))
    n_bad = 0
    total_problems = 0
    for fname in files:
        with open(os.path.join(input_text_dir, fname), encoding="utf-8") as f:
            text = f.read()
        problems = check_file(text)
        if problems:
            n_bad += 1
            total_problems += len(problems)
            print(f"[{fname}]")
            for p in problems:
                print(f"    {p}")

    print(f"\nĐã kiểm tra {len(files)} file.")
    print(f"Số file có lỗi chia vùng (gap/overlap): {n_bad}/{len(files)}")
    print(f"Tổng số lỗi: {total_problems}")
    if total_problems == 0:
        print("=> OK - mọi file đều được chia vùng lõi liên tục, không gap không overlap.")
    else:
        print("=> CÒN LỖI - assign_core_zones() vẫn chưa đúng, cần xem lại trước khi infer.")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check_directory(sys.argv[1])
    else:
        # Demo offline: 1 case gây gap ở bản sửa lần 1 (covered_until) để
        # chắc chắn bản hiện tại (midpoint) không còn dính.
        import tempfile

        words_normal = "Benh nhan duoc chan doan mac benh " * 20
        long_run = "A" * 380
        text = words_normal[:200] + long_run + words_normal[200:]

        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "demo.txt"), "w", encoding="utf-8").write(text)
            check_directory(d)
