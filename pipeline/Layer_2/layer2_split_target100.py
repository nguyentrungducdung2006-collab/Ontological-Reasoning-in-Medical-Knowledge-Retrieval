# -*- coding: utf-8 -*-
"""
TẦNG 2 - Chia 3 phần (train / validation ưu tiên / test giữ riêng) cho 100
file gán nhãn giống văn phong BTC nhất, đang nằm CHUNG 1 thư mục với ~1490
file cũ (tên 1.json..100.json, không trùng tên với file cũ - đã xác nhận).

Vì sao cần file này: layer2_finetune_phobert.py tự động chia train/validation
BẰNG NGẪU NHIÊN trên TOÀN BỘ file trong LABELED_DIR (group_split_by_file).
Nếu để mặc định, 100 file "giống BTC nhất" chỉ có ~10% cơ hội ngẫu nhiên lọt
vào validation - không đảm bảo validation phản ánh đúng văn phong thật của
BTC. File này:
  1. Rút NGẪU NHIÊN (seed cố định) N_HOLDOUT file ra khỏi thư mục hoàn toàn
     -> HOLD_OUT_DIR, dùng làm tập TEST nội bộ, KHÔNG BAO GIỜ được đưa lại
     vào LABELED_DIR (tránh đúng lỗi rò rỉ dữ liệu đã gặp trước đây).
  2. Chọn tiếp N_FORCE_VAL file - vẫn NẰM YÊN trong thư mục (không di
     chuyển), chỉ ghi TÊN các file này ra FORCE_VAL_LIST_PATH, để
     layer2_finetune_phobert.py ép các file này LUÔN vào validation (xem
     tham số force_val_files trong group_split_by_file của file đó).
  3. Phần còn lại (100 - N_HOLDOUT - N_FORCE_VAL file target, + toàn bộ file
     cũ) không đụng tới - vẫn là pool train/validation ngẫu nhiên như cũ.

Chạy 1 LẦN DUY NHẤT trước khi train (chạy lại sẽ báo lỗi vì HOLD_OUT_DIR đã
có file, tránh rút holdout 2 lần làm sai tập test).
"""

import json
import os
import random
import re
import shutil

# Sửa các đường dẫn này trước khi chạy trên Colab
MERGED_DIR = "/content/drive/MyDrive/btc_backup/claude_labeled_merged"
HOLD_OUT_DIR = "/content/drive/MyDrive/btc_backup/claude_labeled_100_holdout_test"
FORCE_VAL_LIST_PATH = "/content/drive/MyDrive/btc_backup/force_val_files.json"

N_HOLDOUT = 15
N_FORCE_VAL = 15
SEED = 42

_TARGET_NAME_RE = re.compile(r"^(\d{1,3})\.json$")


def find_target_100(merged_dir):
    """Nhận diện đúng 100 file 'giống BTC nhất' bằng tên file: số nguyên
    thuần từ 1 đến 100 (vd '1.json'...'100.json'). Giả định này dựa trên
    xác nhận của người dùng: 100 file cũ KHÔNG bị trùng tên với dải 1-100."""
    targets = []
    for fname in os.listdir(merged_dir):
        m = _TARGET_NAME_RE.match(fname)
        if m and 1 <= int(m.group(1)) <= 100:
            targets.append(fname)
    return sorted(targets, key=lambda f: int(f.split(".")[0]))


def main():
    if not os.path.isdir(MERGED_DIR):
        print(f"LỖI: không tìm thấy '{MERGED_DIR}' - sửa MERGED_DIR ở đầu file.")
        return
    if os.path.isdir(HOLD_OUT_DIR) and os.listdir(HOLD_OUT_DIR):
        print(f"LỖI: '{HOLD_OUT_DIR}' đã có file - script này chỉ chạy 1 lần. "
              f"Nếu muốn chạy lại từ đầu, tự kiểm tra và dọn thư mục này trước.")
        return

    targets = find_target_100(MERGED_DIR)
    print(f"Tìm thấy {len(targets)} file target (tên 1.json..100.json) trong {MERGED_DIR}")
    if len(targets) != 100:
        print("  CẢNH BÁO: không đúng 100 file như kỳ vọng - kiểm tra lại trước khi tiếp tục "
              "(có thể do tên file cũ trùng dải 1-100, hoặc thiếu file).")

    rnd = random.Random(SEED)
    rnd.shuffle(targets)

    holdout = targets[:N_HOLDOUT]
    force_val = targets[N_HOLDOUT:N_HOLDOUT + N_FORCE_VAL]
    rest = targets[N_HOLDOUT + N_FORCE_VAL:]

    os.makedirs(HOLD_OUT_DIR, exist_ok=True)
    for fname in holdout:
        shutil.move(os.path.join(MERGED_DIR, fname), os.path.join(HOLD_OUT_DIR, fname))
    print(f"- Đã chuyển {len(holdout)} file sang {HOLD_OUT_DIR}/ (test giữ riêng, "
          f"không bao giờ đưa lại vào thư mục train): {holdout}")

    with open(FORCE_VAL_LIST_PATH, "w", encoding="utf-8") as f:
        json.dump(force_val, f, ensure_ascii=False, indent=2)
    print(f"- Đã ghi {len(force_val)} tên file vào {FORCE_VAL_LIST_PATH} "
          f"(vẫn nằm trong {MERGED_DIR}, sẽ bị layer2_finetune_phobert.py ép vào "
          f"validation): {force_val}")

    print(f"- {len(rest)} file target còn lại + toàn bộ file cũ vẫn ở nguyên trong "
          f"{MERGED_DIR}, tham gia chia train/validation ngẫu nhiên như bình thường.")
    print("\nXong. Nhớ: HOLD_OUT_DIR tuyệt đối không đưa vào LABELED_DIR khi train.")


if __name__ == "__main__":
    main()
