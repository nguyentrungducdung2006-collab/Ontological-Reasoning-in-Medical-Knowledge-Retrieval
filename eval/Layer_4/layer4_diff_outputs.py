# -*- coding: utf-8 -*-
"""
SO SÁNH 2 output Tầng 4 (cũ vs mới) để tìm CHÍNH XÁC entity nào khác nhau -
dùng khi điểm J_assertion đổi (tăng/giảm) sau khi đổi input Tầng 2, nhưng
Tầng 4 (rule) không đổi gì, để biết khác biệt đến từ đâu thay vì đoán.

CÁCH GHÉP ENTITY giữa 2 bản: ưu tiên khớp CHÍNH XÁC (type, position); nếu
không khớp được (vì fix Tầng 2 có thể làm lệch vài ký tự ở biên chunk),
thử khớp theo (type, text) - vẫn không khớp được thì coi là "chỉ có ở 1
bản" (entity xuất hiện/biến mất giữa 2 bản).

In ra, theo từng file:
  - Entity chỉ có ở bản CŨ (biến mất ở bản mới) - nghi ngờ hàng đầu cho lý
    do giảm điểm nếu đây là entity có assertions.
  - Entity chỉ có ở bản MỚI (xuất hiện thêm).
  - Entity có ở CẢ HAI nhưng field "assertions" KHÁC NHAU.

Chạy: python3 layer4_diff_outputs.py <OLD_DIR> <NEW_DIR>
"""

import json
import os
import sys


def _load_dir(d):
    out = {}
    for fname in sorted(f for f in os.listdir(d) if f.endswith(".json")):
        out[fname] = json.load(open(os.path.join(d, fname), encoding="utf-8"))
    return out


def _key_pos(e):
    pos = e.get("position") or [None, None]
    return (e.get("type"), pos[0], pos[1])


def _key_text(e):
    return (e.get("type"), e.get("text"))


def diff_file(old_entities, new_entities):
    old_by_pos = {_key_pos(e): e for e in old_entities}
    new_by_pos = {_key_pos(e): e for e in new_entities}

    matched_old_idx = set()
    matched_new_idx = set()
    only_old, only_new, changed = [], [], []

    # 1) khớp chính xác theo position trước.
    for k, e_old in old_by_pos.items():
        if k in new_by_pos:
            e_new = new_by_pos[k]
            matched_old_idx.add(id(e_old))
            matched_new_idx.add(id(e_new))
            if e_old.get("assertions") != e_new.get("assertions"):
                changed.append((e_old, e_new))

    # 2) phần chưa khớp - thử khớp theo (type, text).
    remaining_old = [e for e in old_entities if id(e) not in matched_old_idx]
    remaining_new = [e for e in new_entities if id(e) not in matched_new_idx]
    new_by_text = {}
    for e in remaining_new:
        new_by_text.setdefault(_key_text(e), []).append(e)

    still_only_old = []
    for e_old in remaining_old:
        candidates = new_by_text.get(_key_text(e_old), [])
        if candidates:
            e_new = candidates.pop(0)
            matched_old_idx.add(id(e_old))
            matched_new_idx.add(id(e_new))
            if e_old.get("assertions") != e_new.get("assertions"):
                changed.append((e_old, e_new))
        else:
            still_only_old.append(e_old)

    only_old = still_only_old
    only_new = [e for e in remaining_new if id(e) not in matched_new_idx]

    return only_old, only_new, changed


def diff_directories(old_dir, new_dir, only_types=("TRIỆU_CHỨNG", "CHẨN_ĐOÁN", "THUỐC")):
    old_data = _load_dir(old_dir)
    new_data = _load_dir(new_dir)
    common_files = sorted(set(old_data) & set(new_data))
    if set(old_data) != set(new_data):
        missing_in_new = set(old_data) - set(new_data)
        missing_in_old = set(new_data) - set(old_data)
        if missing_in_new:
            print(f"CẢNH BÁO: {len(missing_in_new)} file có ở OLD nhưng không có ở NEW: {sorted(missing_in_new)[:5]}...")
        if missing_in_old:
            print(f"CẢNH BÁO: {len(missing_in_old)} file có ở NEW nhưng không có ở OLD: {sorted(missing_in_old)[:5]}...")

    total_only_old = total_only_new = total_changed = 0
    files_affected = 0

    for fname in common_files:
        old_entities = [e for e in old_data[fname] if e.get("type") in only_types]
        new_entities = [e for e in new_data[fname] if e.get("type") in only_types]
        only_old, only_new, changed = diff_file(old_entities, new_entities)

        if only_old or only_new or changed:
            files_affected += 1
            print(f"\n[{fname}]")
            for e in only_old:
                print(f"    CHỈ Ở BẢN CŨ (biến mất): {e.get('type')} '{e.get('text')}' {e.get('position')} assertions={e.get('assertions')}")
            for e in only_new:
                print(f"    CHỈ Ở BẢN MỚI (xuất hiện thêm): {e.get('type')} '{e.get('text')}' {e.get('position')} assertions={e.get('assertions')}")
            for e_old, e_new in changed:
                print(
                    f"    ASSERTIONS ĐỔI: {e_new.get('type')} '{e_new.get('text')}' {e_new.get('position')} "
                    f"CŨ={e_old.get('assertions')} -> MỚI={e_new.get('assertions')}"
                )

        total_only_old += len(only_old)
        total_only_new += len(only_new)
        total_changed += len(changed)

    print(f"\n=== TỔNG KẾT ({len(common_files)} file chung) ===")
    print(f"Số file có khác biệt: {files_affected}/{len(common_files)}")
    print(f"Entity CHỈ CÓ Ở BẢN CŨ (biến mất ở bản mới): {total_only_old}")
    print(f"Entity CHỈ CÓ Ở BẢN MỚI (xuất hiện thêm): {total_only_new}")
    print(f"Entity CÓ Ở CẢ HAI nhưng assertions đổi: {total_changed}")
    if total_only_old > total_only_new:
        print(
            "=> Bản MỚI đang MẤT entity so với bản CŨ nhiều hơn là được thêm - "
            "khớp với khả năng giảm J_assertion (entity biến mất = 0 điểm cho toàn bộ entity đó)."
        )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        diff_directories(sys.argv[1], sys.argv[2])
    else:
        # Demo offline nhỏ.
        import tempfile

        old_entities = [
            {"type": "TRIỆU_CHỨNG", "text": "sốt", "position": [10, 13], "assertions": []},
            {"type": "CHẨN_ĐOÁN", "text": "viêm phổi", "position": [50, 59], "assertions": ["isNegated"]},
            {"type": "THUỐC", "text": "doxycyclin", "position": [80, 90], "assertions": []},
        ]
        new_entities = [
            {"type": "TRIỆU_CHỨNG", "text": "sốt", "position": [10, 13], "assertions": ["isNegated"]},  # assertions đổi
            {"type": "THUỐC", "text": "doxycyclin", "position": [81, 91], "assertions": []},  # lệch 1 ký tự vị trí nhưng text giống -> vẫn khớp qua fallback
            # "viêm phổi" biến mất hoàn toàn ở bản mới -> only_old
        ]
        with tempfile.TemporaryDirectory() as od, tempfile.TemporaryDirectory() as nd:
            json.dump(old_entities, open(os.path.join(od, "demo.json"), "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(new_entities, open(os.path.join(nd, "demo.json"), "w", encoding="utf-8"), ensure_ascii=False)
            diff_directories(od, nd)
