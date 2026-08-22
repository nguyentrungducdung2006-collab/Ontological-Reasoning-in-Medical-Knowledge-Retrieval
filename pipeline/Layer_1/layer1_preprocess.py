# -*- coding: utf-8 -*-
"""
TẦNG 1 - TIỀN XỬ LÝ văn bản y khoa tự do.

Nguyên tắc bất biến (KHÔNG được vi phạm ở bất kỳ tầng nào phía sau):
    Mọi "position" trả về CUỐI CÙNG phải là offset ký tự trên text GỐC,
    y hệt file .txt của BTC, không qua bất kỳ chuẩn hoá/biến đổi nào.

Vì sao phải nói rõ điều này: kiểm tra thật trên 100 file input BTC, có
20/100 file chứa Unicode dạng NFD (dấu tiếng Việt viết bằng ký tự tổ hợp
rời, vd "ế" = "e" + dấu mũ + dấu sắc, 3 ký tự) trộn lẫn NFC (1 ký tự dựng
sẵn). Nếu gọi unicodedata.normalize('NFC', text) sẽ làm THAY ĐỔI SỐ LƯỢNG
KÝ TỰ của những đoạn đó -> mọi offset tính sau đó bị lệch, chấm WER sai
hoàn toàn. Do đó module này KHÔNG BAO GIỜ ghi đè lên text gốc; các bản
chuẩn hoá (nếu cần cho so khớp nội bộ ở tầng sau) chỉ tồn tại dưới dạng
bản sao riêng, không dùng để tính position.

Nhiệm vụ tầng này:
  1. Đọc text gốc, giữ nguyên 100% (không strip, không normalize).
  2. Tách "clause" (mệnh đề/dòng) kèm offset gốc - phục vụ tầng 4 (assertion)
     để giới hạn phạm vi tìm từ phủ định/tiền sử/người nhà trong đúng 1
     clause, tránh phủ định ở câu này lan sang entity ở câu khác.
  3. Phát hiện các mốc cấu trúc làm tín hiệu phụ cho tầng sau:
       - heading đánh số ("1.  Tiền sử bệnh...")
       - bullet ("- ...", "• ...")
       - placeholder kiểu "[Ngày]", "[Tên bác sĩ]" (văn bản mẫu/dịch)
       - chuỗi bị che dấu "***...' (thường là tên thuốc bị BTC redact -
         đã kiểm chứng: xuất hiện ở 30/100 file thật, và model hiện tại
         NHẬN ĐÚNG các đoạn này là THUỐC, nên tầng sau nên tận dụng tín
         hiệu này thay vì bỏ qua)

Chạy: python3 layer1_preprocess.py
(sửa INPUT_DIR/OUTPUT_PATH bên dưới trước khi chạy)
"""

import json
import os
import re
import unicodedata

# Sửa 2 đường dẫn này trước khi chạy trên Colab
INPUT_DIR = "/content/drive/MyDrive/btc/model1_input"
OUTPUT_PATH = "/content/drive/MyDrive/btc/layer1_output.jsonl"


# ---------------------------------------------------------------------------
# 1. Đọc file - giữ nguyên tuyệt đối
# ---------------------------------------------------------------------------

def load_raw_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()  # KHÔNG .strip(), KHÔNG normalize


def is_mixed_unicode_form(text):
    """Chỉ để CẢNH BÁO/thống kê, không dùng để sửa text."""
    return unicodedata.normalize("NFC", text) != text


# ---------------------------------------------------------------------------
# 2. Tách clause, giữ offset gốc
# ---------------------------------------------------------------------------

# Ranh giới mệnh đề "chắc chắn": xuống dòng, hoặc dấu . ! ? ; theo sau bởi
# khoảng trắng + chữ hoa/số (tránh cắt nhầm số thập phân "8.5fr", "0.4 MG/ML",
# hoặc viết tắt "Tp.HCM"). Dấu phẩy KHÔNG dùng làm ranh giới cứng (nhiều câu
# liệt kê triệu chứng cách nhau bằng phẩy vẫn thuộc cùng 1 mệnh đề cho mục
# đích xác định phạm vi phủ định).
_SENT_BOUNDARY = re.compile(
    r"(?<=[.!?;])\s+(?=[A-ZĐÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ0-9•\-])"
)
_DECIMAL_GUARD = re.compile(r"\d\.\d")  # dấu . nằm giữa 2 chữ số -> không cắt
_LIST_MARKER_GUARD = re.compile(r"^\s*\d{1,3}\.$")  # "1." đầu dòng (heading đánh số) -> không cắt


def split_clauses(text):
    """Trả về list (start, end, text) - KHÔNG đổi text, chỉ cắt theo offset."""
    clauses = []
    # bước 1: cắt theo dòng (ranh giới mạnh nhất trong dữ liệu có cấu trúc
    # bullet/heading như đã thấy thật)
    line_start = 0
    for line in text.splitlines(keepends=True):
        line_end = line_start + len(line)
        stripped = line.strip("\n\r")
        if stripped.strip():
            # bước 2: trong 1 dòng, cắt tiếp theo dấu câu kết câu
            offset_in_line = 0
            for part in _split_by_sentence_boundary(stripped):
                p_start = line_start + offset_in_line
                p_end = p_start + len(part)
                if part.strip():
                    clauses.append((p_start, p_end, part))
                offset_in_line = p_end - line_start
        line_start = line_end
    return clauses


def _split_by_sentence_boundary(line):
    """Cắt 1 dòng thành các mệnh đề con theo _SENT_BOUNDARY, bảo toàn ký tự
    (ghép lại đúng bằng original line, không mất/thêm ký tự nào)."""
    parts = []
    last = 0
    for m in _SENT_BOUNDARY.finditer(line):
        cut = m.start()  # m.start() đã là vị trí NGAY SAU dấu câu (lookbehind
        # không tiêu thụ ký tự) - trước đây +1 làm lệch 1 ký tự khoảng trắng
        # sang sai vế, khiến guard heading bên dưới không khớp được
        # guard: nếu dấu câu là '.' nằm giữa 2 số (thập phân) thì bỏ qua
        if line[cut - 1] == "." and _DECIMAL_GUARD.match(line[cut - 2 : cut + 1] or ""):
            continue
        # guard: nếu phần trước cut chỉ là số thứ tự đầu dòng ("1.") -> đây là
        # heading đánh số, không phải kết câu, không cắt ở đây
        if _LIST_MARKER_GUARD.match(line[:cut]):
            continue
        parts.append(line[last:cut])
        last = cut
    parts.append(line[last:])
    # đảm bảo ghép lại parts == line (bất biến bắt buộc)
    assert "".join(parts) == line, "Lỗi cắt clause: mất/thêm ký tự!"
    return parts


# ---------------------------------------------------------------------------
# 3. Phát hiện mốc cấu trúc (structural markers)
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^\s*\d+\.\s+\S")
_BULLET_RE = re.compile(r"^\s*[-•]\s+\S")
_PLACEHOLDER_RE = re.compile(r"\[[^\[\]]{1,40}\]")
_REDACTED_RE = re.compile(r"\*{3,}")


def detect_structural_markers(text):
    markers = []
    for m in _PLACEHOLDER_RE.finditer(text):
        markers.append({"type": "placeholder", "start": m.start(), "end": m.end(), "text": m.group()})
    for m in _REDACTED_RE.finditer(text):
        markers.append({"type": "redacted", "start": m.start(), "end": m.end(), "text": m.group()})
    markers.sort(key=lambda x: x["start"])
    return markers


def annotate_lines(text):
    """Đánh dấu từng dòng: heading/bullet hay không - tín hiệu phụ, không
    ảnh hưởng offset."""
    lines_info = []
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\n\r")
        lines_info.append(
            {
                "start": pos,
                "end": pos + len(stripped),
                "is_heading": bool(_HEADING_RE.match(stripped)),
                "is_bullet": bool(_BULLET_RE.match(stripped)),
            }
        )
        pos += len(line)
    return lines_info


# ---------------------------------------------------------------------------
# 4. Xử lý 1 file -> dict kết quả
# ---------------------------------------------------------------------------

def process_file(path):
    text = load_raw_text(path)
    clauses = split_clauses(text)

    # kiểm tra bất biến: mọi clause phải khớp đúng substring tại vị trí của nó
    for (s, e, t) in clauses:
        assert text[s:e] == t, f"Lệch offset clause trong {path}: [{s}:{e}]"

    return {
        "file": os.path.basename(path),
        "text": text,  # NGUYÊN VẸN - dùng làm nguồn tính mọi position sau này
        "length": len(text),
        "mixed_unicode_form": is_mixed_unicode_form(text),
        "lines": annotate_lines(text),
        "clauses": [{"start": s, "end": e, "text": t} for (s, e, t) in clauses],
        "structural_markers": detect_structural_markers(text),
    }


def main():
    if not os.path.isdir(INPUT_DIR):
        print(f"LỖI: không tìm thấy thư mục '{INPUT_DIR}' - sửa INPUT_DIR ở đầu file cho đúng.")
        return
    txt_files = sorted(
        (f for f in os.listdir(INPUT_DIR) if f.endswith(".txt")),
        key=lambda x: int(x.split(".")[0]) if x.split(".")[0].isdigit() else x,
    )
    print(f"Tìm thấy {len(txt_files)} file trong {INPUT_DIR}")
    n_mixed, n_markers, n_clauses = 0, 0, 0
    with open(OUTPUT_PATH, "w", encoding="utf-8") as out_f:
        for fname in txt_files:
            result = process_file(os.path.join(INPUT_DIR, fname))
            if result["mixed_unicode_form"]:
                n_mixed += 1
            n_markers += len(result["structural_markers"])
            n_clauses += len(result["clauses"])
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Xong {len(txt_files)} file -> {OUTPUT_PATH}")
    print(f"  - {n_mixed} file có Unicode NFC/NFD trộn lẫn (đã giữ nguyên, không sửa)")
    print(f"  - {n_clauses} clause tổng cộng")
    print(f"  - {n_markers} structural marker (placeholder/redacted) phát hiện được")


if __name__ == "__main__":
    main()
