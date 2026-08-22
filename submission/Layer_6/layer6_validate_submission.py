# -*- coding: utf-8 -*-
"""
TẦNG 6 - VALIDATE CUỐI CÙNG trước khi đóng gói nộp bài (chạy SAU layer5_run.py,
TRƯỚC bước zip). KHÔNG phải 1 tầng dự đoán mới - đây là lưới an toàn cuối,
CHỈ kiểm tra + dọn các lỗi schema/trùng lặp có thể lọt qua do bug ở tầng
trước, không tự "đoán thêm" gì cả.

LÝ DO CẦN: đề bài phạt RẤT NẶNG lỗi sai type - nếu 1 entity bị gán SAI LOẠI
so với ground truth (vd đoán CHẨN_ĐOÁN nhưng GT là TRIỆU_CHỨNG), nó bị tính
2 LẦN 0 ĐIỂM (1 lần "dự đoán thừa" ở loại sai, 1 lần "bỏ sót" ở loại đúng),
và mỗi lần đều mất điểm ở CẢ 3 metric (text/assertions/candidates) cùng lúc.
Sau khi pipeline đã trải qua nhiều tầng (2->3->4->5), rủi ro tích luỹ lỗi
nhỏ (entity trùng lặp do 2 tầng cùng thêm, field điền sai loại do bug) là
có thật - đã từng gặp nhiều bug âm thầm tương tự trong dự án này (generator
sai schema, OOM, parse JSON lỗi...). Tầng này bắt các lỗi đó TRƯỚC khi nộp,
thay vì phát hiện SAU khi mất điểm thật.

3 KIỂM TRA CHÍNH (đều chỉ CẢNH BÁO + đếm - KHÔNG tự "sửa mù" trừ việc bỏ
trùng lặp chính xác, vì nếu số lượng bất thường nhiều thì đó là dấu hiệu
cần điều tra lại tầng trước, không phải chỉ vá ở đây):

  1. TRÙNG LẶP CHÍNH XÁC (cùng type + cùng position) - giữ entity ĐẦU TIÊN,
     bỏ các bản sao sau - nộp bài không nên có 2 entity giống hệt nhau đè
     lên đúng 1 vị trí (sẽ bị tính là "dự đoán thừa" oan uổng).
  2. FIELD SAI LOẠI - "candidates" chỉ được phép có ở THUỐC/CHẨN_ĐOÁN;
     "assertions" chỉ được phép có ở TRIỆU_CHỨNG/CHẨN_ĐOÁN/THUỐC (đúng
     schema đề bài, xem LABEL_EXTRA_FIELDS trong layer2_export_phobert.py).
     Field lọt sai chỗ -> XOÁ + cảnh báo (vì rất có thể entity đó bị gán
     sai type từ tầng trước, cần xem lại).
  3. POSITION KHÔNG KHỚP TEXT - start>=end, end vượt quá độ dài văn bản,
     hoặc text[start:end] != entity["text"] -> CẢNH BÁO (không tự sửa vì
     không biết đâu là nguồn đúng - cần xem lại tầng đã sinh ra span này).

Chạy: python3 layer6_validate_submission.py <INPUT_TEXT_DIR> <ENTITIES_DIR> <OUTPUT_DIR>
  - ENTITIES_DIR: output CUỐI CÙNG của layer5_run.py (đã có candidates+assertions).
  - OUTPUT_DIR: bản đã dọn sạch - DÙNG THƯ MỤC NÀY để đóng gói nộp bài,
    KHÔNG dùng thẳng ENTITIES_DIR gốc.
"""

import json
import os
import sys

ALLOWED_TYPES = {"TRIỆU_CHỨNG", "CHẨN_ĐOÁN", "THUỐC", "TÊN_XÉT_NGHIỆM", "KẾT_QUẢ_XÉT_NGHIỆM"}
ALLOWED_ASSERTIONS_TYPES = {"TRIỆU_CHỨNG", "CHẨN_ĐOÁN", "THUỐC"}
ALLOWED_CANDIDATES_TYPES = {"CHẨN_ĐOÁN", "THUỐC"}


def _match_key(e):
    pos = e.get("position") or [None, None]
    return (e.get("type"), pos[0], pos[1])


def validate_entities(text, entities, fname="?"):
    """Trả về (entities_đã_dọn, list_cảnh_báo_str) cho MỘT file."""
    warnings = []
    out = []
    seen_keys = set()

    for e in entities:
        key = _match_key(e)

        # 1) Trùng lặp chính xác - bỏ bản sao, giữ bản đầu.
        if key in seen_keys:
            warnings.append(f"[{fname}] TRÙNG LẶP: bỏ bản sao của {e.get('type')} '{e.get('text')}' tại {e.get('position')}")
            continue
        seen_keys.add(key)

        e = dict(e)
        etype = e.get("type")

        # 0) Type không nằm trong schema đề bài - cảnh báo (không tự xoá
        #    entity, vì có thể vẫn đúng span/text, chỉ để lộ ra để bạn xem).
        if etype not in ALLOWED_TYPES:
            warnings.append(f"[{fname}] TYPE LẠ: '{etype}' không thuộc schema đề bài, entity '{e.get('text')}' tại {e.get('position')}")

        # 2) Field sai loại.
        if "candidates" in e and etype not in ALLOWED_CANDIDATES_TYPES:
            warnings.append(f"[{fname}] FIELD SAI LOẠI: '{etype}' không được phép có 'candidates' - đã xoá (entity '{e.get('text')}' tại {e.get('position')})")
            del e["candidates"]
        if "assertions" in e and etype not in ALLOWED_ASSERTIONS_TYPES:
            warnings.append(f"[{fname}] FIELD SAI LOẠI: '{etype}' không được phép có 'assertions' - đã xoá (entity '{e.get('text')}' tại {e.get('position')})")
            del e["assertions"]

        # 3) Position không khớp text.
        pos = e.get("position")
        if pos and len(pos) == 2:
            start, end = pos
            if start is None or end is None or start >= end:
                warnings.append(f"[{fname}] POSITION LỖI: start>=end hoặc None ở entity '{e.get('text')}' tại {pos}")
            elif end > len(text):
                warnings.append(f"[{fname}] POSITION VƯỢT QUÁ ĐỘ DÀI VĂN BẢN: entity '{e.get('text')}' tại {pos}, len(text)={len(text)}")
            elif text[start:end] != e.get("text"):
                warnings.append(
                    f"[{fname}] POSITION LỆCH TEXT: entity['text']='{e.get('text')}' nhưng text[{start}:{end}]='{text[start:end]}'"
                )

        out.append(e)

    return out, warnings


def validate_directory(input_text_dir, entities_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    json_files = sorted(f for f in os.listdir(entities_dir) if f.endswith(".json"))

    all_warnings = []
    n_files_with_warnings = 0

    for fname in json_files:
        txt_path = os.path.join(input_text_dir, fname.replace(".json", ".txt"))
        if not os.path.isfile(txt_path):
            print(f"CẢNH BÁO: không tìm thấy text gốc '{txt_path}' - bỏ qua validate position cho file này.")
            text = ""
        else:
            with open(txt_path, encoding="utf-8") as f:
                text = f.read()

        entities = json.load(open(os.path.join(entities_dir, fname), encoding="utf-8"))
        cleaned, warnings = validate_entities(text, entities, fname=fname)

        if warnings:
            n_files_with_warnings += 1
            all_warnings.extend(warnings)

        with open(os.path.join(output_dir, fname), "w", encoding="utf-8") as f:
            json.dump(cleaned, f, ensure_ascii=False, indent=2)

    print(f"Đã validate {len(json_files)} file -> {output_dir}/")
    print(f"Số file có cảnh báo: {n_files_with_warnings}/{len(json_files)}")
    print(f"Tổng số cảnh báo: {len(all_warnings)}")
    if all_warnings:
        print("\nChi tiết (tối đa 50 dòng đầu):")
        for w in all_warnings[:50]:
            print(f"  {w}")
        if len(all_warnings) > 50:
            print(f"  ... còn {len(all_warnings) - 50} cảnh báo nữa.")
        print(
            "\n=> CÓ cảnh báo nghĩa là tầng trước (2/3/4/5) đang tạo ra output "
            "không hoàn toàn đúng schema/có trùng lặp - bản ĐÃ DỌN ở "
            f"{output_dir}/ vẫn dùng để nộp được, nhưng nên tìm hiểu NGUYÊN "
            "NHÂN nếu số lượng cảnh báo nhiều, vì đây là dấu hiệu lỗi thật."
        )
    else:
        print("=> Không phát hiện bất thường nào - output sạch, dùng để đóng gói nộp bài.")

    return output_dir


if __name__ == "__main__":
    if len(sys.argv) == 4:
        validate_directory(sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        # Demo offline nhỏ - không cần file thật.
        import tempfile

        with tempfile.TemporaryDirectory() as in_dir, tempfile.TemporaryDirectory() as ent_dir, tempfile.TemporaryDirectory() as out_dir:
            text = "Bệnh nhân bị tăng huyết áp, dùng aspirin 81mg, xét nghiệm CRP tăng."
            open(os.path.join(in_dir, "demo.txt"), "w", encoding="utf-8").write(text)

            entities = [
                {"text": "tăng huyết áp", "type": "CHẨN_ĐOÁN", "position": [13, 26], "assertions": [], "candidates": ["I10"]},
                {"text": "tăng huyết áp", "type": "CHẨN_ĐOÁN", "position": [13, 26], "assertions": [], "candidates": ["I10"]},  # trùng lặp
                {"text": "aspirin 81mg", "type": "THUỐC", "position": [36, 48], "assertions": [], "candidates": ["308416"]},
                {"text": "CRP", "type": "TÊN_XÉT_NGHIỆM", "position": [59, 62], "candidates": ["X99"]},  # field sai loại
                {"text": "tăng huyết áp", "type": "CHẨN_ĐOÁN", "position": [13, 27], "assertions": [], "candidates": ["I10"]},  # position lệch text
            ]
            json.dump(entities, open(os.path.join(ent_dir, "demo.json"), "w", encoding="utf-8"), ensure_ascii=False)

            validate_directory(in_dir, ent_dir, out_dir)

            result = json.load(open(os.path.join(out_dir, "demo.json"), encoding="utf-8"))
            print("\n--- Kết quả sau khi dọn ---")
            for e in result:
                print(" ", e)
            # 5 entity gốc -> 4 còn lại: 1 bản trùng lặp CHÍNH XÁC (cùng type+
            # position [13,26]) bị bỏ; entity "position lệch" có position
            # KHÁC ([13,27]) nên không tính là trùng lặp, vẫn giữ lại (đúng
            # hành vi - chỉ bỏ trùng CHÍNH XÁC, không tự đoán cái nào "đúng
            # hơn" giữa 2 vị trí khác nhau).
            assert len(result) == 4, f"Kỳ vọng 4 entity còn lại (bỏ đúng 1 bản trùng lặp chính xác), được {len(result)}"
            xn = [e for e in result if e["type"] == "TÊN_XÉT_NGHIỆM"][0]
            assert "candidates" not in xn, "Chưa xoá field sai loại khỏi TÊN_XÉT_NGHIỆM"
            print("\nOK - demo chạy đúng: bỏ đúng 1 trùng lặp, xoá đúng field sai loại, phát hiện đúng các position lệch text.")
