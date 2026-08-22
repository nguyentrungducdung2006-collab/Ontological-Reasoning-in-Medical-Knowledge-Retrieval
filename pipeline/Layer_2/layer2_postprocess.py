# -*- coding: utf-8 -*-
"""
TẦNG 2 (hậu xử lý) - Làm sạch output của layer2_export_phobert.py bằng các
rule tất định (KHÔNG dùng LLM, không cần GPU), nhắm đúng các nhóm lỗi đã đo
được thật trên 15 file HOLD_OUT_DIR:
  DỰ ĐOÁN THỪA (30 ca, soi TÊN_XÉT_NGHIỆM) -> filter_out_of_schema()
  LỆCH RANH GIỚI (14 ca, soi TÊN_XÉT_NGHIỆM) -> extend_parenthetical_spans()
  BỎ SÓT (33/162 entity TRIỆU_CHỨNG/CHẨN_ĐOÁN/THUỐC, soi trên entity THẬT đã
  verify khớp 15 file ground truth có gán nhãn assertions) ->
  propagate_duplicate_mentions() (xem mục 3 dưới).

------------------------------------------------------------------------
1) filter_out_of_schema(entities, text)
   Loại bỏ entity mà VỊ TRÍ của nó chồng lấn 1 cụm từ chỉ THỦ THUẬT ĐIỀU
   TRỊ/CAN THIỆP - nhóm này đã được xác định từ đầu dự án là NGOÀI PHẠM VI
   schema (chỉ chẩn đoán/xét nghiệm mới được gán nhãn, không gán thủ thuật
   điều trị) nhưng model vẫn nhầm gán TÊN_XÉT_NGHIỆM. Lỗi thật đã gặp:
   'chọc dò màng phổi', 'chọc dò dịch ổ bụng', 'thủ thuật TIPS' (11.json),
   các mảnh 'ống'/'nội'/'khí quản' tách từ 1 cụm đặt-ống-nội-khí-quản
   (56.json). Áp dụng KHÔNG PHÂN BIỆT type dự đoán, vì các cụm này không
   được gán nhãn ở BẤT KỲ loại nào trong 5 loại.

   Danh sách _DENYLIST_PHRASES CHƯA ĐẦY ĐỦ - đây là danh sách khởi điểm dựa
   trên lỗi thật đã quan sát; nên bổ sung thêm khi gặp ca mới qua
   layer2_diagnose_errors.py.

2) extend_parenthetical_spans(entities, text)
   Sửa lệch ranh giới CÓ HỆ THỐNG ở tên ghép dạng "X (Y)" (viết tắt/diễn
   giải trong ngoặc ngay sau tên chính) - lỗi thật đã gặp: model dự đoán
   'cea' nhưng đúng ra là 'cea (kháng nguyên ung thư phôi)'; 'hct
   (hematocrit' (thiếu dấu đóng ngoặc); 'tiểu cầu (' (cụt ngay sau ngoặc
   mở). Xử lý 2 tình huống:
     a. Entity dự đoán DỪNG NGAY TRƯỚC 1 cụm "(...)" -> mở rộng để gồm
        luôn cụm trong ngoặc.
     b. Entity dự đoán đã có "(" nhưng CHƯA có ")" đóng lại (mất cân bằng
        ngoặc) -> tìm dấu ")" gần nhất phía sau, mở rộng tới đó.
   KHÔNG xử lý được trường hợp cụt nhiều từ mà không có ngoặc liên quan (vd
   'chụp' thay vì 'chụp x-quang ngực', 'chụp cắt lớp vi tính (ct)' thiếu
   'bụng và chậu' phía sau không có ngoặc) - đây là lỗi khác (model yếu ở
   việc nối tiếp cụm danh từ dài), cần thêm dữ liệu train đa dạng cho các
   cụm "chụp X"/"siêu âm X" chứ post-processing tất định không sửa an toàn
   được (dễ mở rộng nhầm sang câu sau).

3) propagate_duplicate_mentions(entities, text)
   Ý TƯỞNG: nếu 1 entity (vd "tiêu chảy", "clopidogrel") đã được model đoán
   ĐÚNG ở 1 vị trí trong tài liệu, nhưng CỤM TEXT Y HỆT (không phân biệt
   hoa/thường) còn xuất hiện Ở NƠI KHÁC (thường trong list liệt kê hoặc nhắc
   lại trong ngoặc) mà chưa có entity nào che phủ -> rất có thể đó CŨNG là
   cùng 1 khái niệm bị model bỏ sót ở lần lặp lại đó -> nhân bản entity sang
   vị trí mới, cùng type.

   LÝ DO: soi 33 ca BỎ SÓT (loại TRIỆU_CHỨNG/CHẨN_ĐOÁN/THUỐC) trên 15 file
   holdout (entity THẬT, đã verify khớp ground truth) cho thấy 14-16/33 ca
   là các lần XUẤT HIỆN LẶP LẠI của 1 entity mà model ĐÃ đoán đúng ở chỗ
   khác trong CÙNG tài liệu (vd "chủ quan sốt" lặp 3 lần trong 1 bullet
   list, "đau ngực (đau ngực)" viết lặp trong ngoặc) - đây là dạng lỗi có
   thể sửa AN TOÀN bằng suy luận nội-tài-liệu, không cần thêm data train.

   RỦI RO ĐÃ ĐO: rule này cũng nhân bản luôn các entity đã đoán SAI (DỰ ĐOÁN
   THỪA có sẵn, vd fragment "bệnh"/"chụp"/"huyết" bị cắt cụt) nếu không lọc
   độ dài - lần đo đầu tiên (không lọc): BỎ SÓT giảm 33->18 nhưng tạo THÊM
   19 DỰ ĐOÁN THỪA mới (net xấu, vì nhân bản cả lỗi sẵn có). Sau khi thêm
   _is_propagation_safe() (chỉ nhân bản cụm nhiều từ >=6 ký tự, tên THUỐC
   đơn từ >=5 ký tự, hoặc từ đơn loại khác >=8 ký tự - tránh nhân bản từ
   ngắn/mơ hồ như "bệnh", "chụp", "huyết"): BỎ SÓT giảm 33->18 (đúng
   16/16-ish ca), CHỈ tạo thêm 7 DỰ ĐOÁN THỪA mới (net RÕ RÀNG có lợi, đánh
   đổi hợp lý cho ưu tiên giảm bỏ sót). Đo bằng layer2_diagnose_duplicate_
   propagation.py (script đo riêng, KHÔNG sửa gì tự động).

   MẶC ĐỊNH TẮT (APPLY_PROPAGATE=False trong main()) - vì vẫn tạo thêm lỗi
   mới (7 ca), nên để người dùng chủ động bật sau khi cân nhắc đánh đổi.

Dùng: gọi postprocess_entities(text, entities) SAU KHI có kết quả từ
predict_document() (layer2_export_phobert.py), TRƯỚC khi ghi ra output
cuối/nộp bài. Truyền apply_propagate=True nếu muốn bật thêm rule 3.

Chạy trực tiếp (main()) sẽ đọc INPUT_TEXT_DIR + RAW_PRED_DIR (output thô
của layer2_export_phobert.py), áp dụng các rule đã bật, ghi ra
CLEAN_OUTPUT_DIR RIÊNG - KHÔNG ghi đè lên RAW_PRED_DIR, để luôn so sánh lại
được trước/sau nếu rule có vấn đề.
"""

import json
import os
import re
import unicodedata

# Sửa các đường dẫn này trước khi chạy trên Colab
INPUT_TEXT_DIR = "/content/drive/MyDrive/btc_backup/model1_input"
RAW_PRED_DIR = "/content/drive/MyDrive/btc_backup/model1_output_phobert"
CLEAN_OUTPUT_DIR = "/content/drive/MyDrive/btc_backup/model1_output_phobert_clean"

# Rule 3 (propagate_duplicate_mentions) - MẶC ĐỊNH TẮT vì tạo thêm 1 lượng
# nhỏ DỰ ĐOÁN THỪA mới (+7/162 trên đo holdout) đổi lấy giảm BỎ SÓT mạnh
# (33->18/162) và tăng J_assertion thật (exact-match 89.51%->93.83% trên đo
# layer4_eval_holdout_real.py) - xem docstring đầu file. Bật nếu đồng ý
# đánh đổi này.
APPLY_PROPAGATE = False

# --- 1) Denylist thủ thuật điều trị/can thiệp (ngoài phạm vi schema) -------
_DENYLIST_PHRASES = [
    "chọc dò",
    "đặt ống",
    "đặt nội khí quản",
    "nội khí quản",
    "đặt catheter",
    "đặt stent",
    "đặt máy tạo nhịp",
    "phẫu thuật",
    "truyền dịch",
    "thủ thuật tips",
    "graft",
    "bypass",
    "nong mạch",
    "can thiệp mạch",
    "mở khí quản",
    "thở máy",
    "cấy ghép",
    "ghép tạng",
]
_DENYLIST_RE = re.compile(
    "|".join(re.escape(p) for p in _DENYLIST_PHRASES), re.IGNORECASE
)


def _overlaps(a_s, a_e, b_s, b_e):
    return a_s < b_e and b_s < a_e


def _find_denylist_spans(text):
    return [(m.start(), m.end()) for m in _DENYLIST_RE.finditer(text)]


def filter_out_of_schema(entities, text):
    """Trả về (kept, dropped) - kept: entity giữ lại; dropped: entity bị
    loại vì chồng lấn 1 cụm thủ thuật điều trị/can thiệp trong _DENYLIST_PHRASES."""
    deny_spans = _find_denylist_spans(text)
    kept, dropped = [], []
    for ent in entities:
        s, e = ent["position"]
        if any(_overlaps(s, e, ds, de) for ds, de in deny_spans):
            dropped.append(ent)
        else:
            kept.append(ent)
    return kept, dropped


_DRUG_DOSAGE_RE = re.compile(
    r"^(\s+\d+(\.\d+)?\s*(mg|mcg|g|ml|iu)\b)(\s*(daily|weekly|bid|qd|tid|mỗi ngày|lần/ngày|lần ngày))?",
    re.IGNORECASE,
)


def extend_drug_dosage(entities, text):
    """Rule AN TOÀN cho type THUỐC: nếu entity đứng ngay trước 1 cụm LIỀU
    LƯỢNG (số + đơn vị mg/mcg/g/ml/iu, có thể kèm tần suất daily/mỗi ngày...)
    -> mở rộng để gồm luôn cụm liều lượng đó. LÝ DO: soi 28 ca LỆCH RANH
    GIỚI trên 15 file holdout thấy 4/4 ca type THUỐC đều bị cụt đúng ngay
    trước cụm liều lượng (vd model đoán 'lasix' nhưng ground truth là
    'lasix 40mg daily') - cùng 1 file (73.json), CÙNG PATTERN. Kiểm tra
    ngược lại: mọi lần THUỐC entity ground truth CÓ liều lượng đi kèm, liều
    lượng luôn nằm NGAY SAU tên thuốc (không có ca nào GT loại trừ liều dù
    liều đứng ngay sau) -> tín hiệu chắc chắn, không mơ hồ như rule (b) mở
    rộng ngoặc trước đây. Đo xác nhận: áp dụng lên 15 file holdout, sửa
    ĐÚNG 4/4 ca (khớp chính xác vị trí ground truth), KHÔNG có ca nào sai
    hoặc mơ hồ - an toàn bật mặc định."""
    fixed = []
    for ent in entities:
        if ent.get("type") != "THUỐC":
            fixed.append(ent)
            continue
        s, e = ent["position"]
        m = _DRUG_DOSAGE_RE.match(text[e : e + 40])
        if m:
            new_e = e + m.end()
            new_ent = dict(ent)
            new_ent["position"] = [s, new_e]
            new_ent["text"] = text[s:new_e]
            fixed.append(new_ent)
            continue
        fixed.append(ent)
    return fixed


def truncate_at_newline(entities, text):
    """Rule AN TOÀN, đo xác nhận 0 rủi ro: cắt entity tại ký tự xuống dòng
    ĐẦU TIÊN trong span (nếu có). LÝ DO: soi 28 ca LỆCH RANH GIỚI trên 15
    file holdout phát hiện 1 ca entity thật lấn sang dòng/mục tiếp theo
    ('phù\\nCác' - đúng ra chỉ 'phù', 'Các' là chữ đầu mục kế tiếp). Kiểm
    tra TOÀN BỘ 162 entity ground truth (5 loại) xác nhận KHÔNG CA NÀO span
    hợp lệ chứa newline -> rule này không thể làm hỏng ca đúng, chỉ có thể
    sửa lỗi lấn dòng. Không cần đo thêm, an toàn bật mặc định."""
    fixed = []
    for ent in entities:
        s, e = ent["position"]
        seg = text[s:e]
        nl = seg.find("\n")
        if nl == -1:
            fixed.append(ent)
            continue
        new_e = s + nl
        if new_e <= s:
            # toàn bộ span bắt đầu bằng newline (hiếm) - bỏ entity rỗng
            continue
        new_ent = dict(ent)
        new_ent["position"] = [s, new_e]
        new_ent["text"] = text[s:new_e]
        fixed.append(new_ent)
    return fixed


# --- 2) Mở rộng span cụt ở tên ghép có ngoặc/viết tắt ----------------------
# TÁCH RIÊNG 2 rule (đo thật trên 15 file holdout cho thấy gộp chung là
# NET NEGATIVE: phá 4 entity đang ĐÚNG thành LỆCH RANH GIỚI + thêm 2 DỰ ĐOÁN
# THỪA mới, chỉ đổi lại sửa được 1 BỎ SÓT). Nguyên nhân: rule (b) dựa trên
# GIẢ ĐỊNH "ngoặc theo sau luôn thuộc về entity" - không phải lúc nào cũng
# đúng (có thể là ghi chú/mệnh đề khác không liên quan tên xét nghiệm). Rule
# (a) dựa trên tín hiệu CHẮC CHẮN hơn nhiều (ngoặc mở dở dang = chắc chắn bị
# cụt giữa chừng), nên tách ra để đo riêng, xác định đúng rule nào an toàn.
_TRAILING_PAREN_RE = re.compile(r"^\s*\([^()]{1,80}\)")


def fix_unbalanced_paren(entities, text):
    """Rule (a) - TÍN HIỆU CHẮC CHẮN: entity đã có '(' nhưng chưa có ')'
    đóng lại trong chính span đã dự đoán -> chắc chắn bị cụt giữa chừng
    trong ngoặc, tìm ')' gần nhất phía sau để đóng lại."""
    fixed = []
    for ent in entities:
        s, e = ent["position"]
        seg = text[s:e]
        if seg.count("(") > seg.count(")"):
            close_idx = text.find(")", e, e + 80)
            if close_idx != -1:
                new_e = close_idx + 1
                new_ent = dict(ent)
                new_ent["position"] = [s, new_e]
                new_ent["text"] = text[s:new_e]
                fixed.append(new_ent)
                continue
        fixed.append(ent)
    return fixed


def extend_trailing_paren(entities, text):
    """Rule (b) - CHỈ LÀ GIẢ ĐỊNH (đã đo thấy net negative, KHÔNG khuyến
    nghị dùng nguyên trạng): entity dừng ngay trước 1 cụm "(...)" bất kỳ ->
    gộp cụm đó vào entity. Giữ lại hàm này để dễ thử nghiệm tinh chỉnh thêm
    (vd chỉ gộp khi nội dung trong ngoặc trông như viết tắt/thuật ngữ, không
    gộp khi là 1 câu/mệnh đề dài), KHÔNG bật mặc định trong pipeline chính."""
    fixed = []
    for ent in entities:
        s, e = ent["position"]
        m = _TRAILING_PAREN_RE.match(text[e : e + 90])
        if m:
            new_e = e + m.end()
            new_ent = dict(ent)
            new_ent["position"] = [s, new_e]
            new_ent["text"] = text[s:new_e]
            fixed.append(new_ent)
            continue
        fixed.append(ent)
    return fixed


def extend_parenthetical_spans(entities, text):
    """Gộp cả 2 rule (a)+(b) - GIỮ LẠI để tương thích ngược, nhưng KHÔNG
    khuyến nghị dùng nữa sau khi đo thấy net negative (xem rule (b) ở trên).
    Dùng fix_unbalanced_paren() riêng thay cho hàm này trong pipeline mới."""
    return extend_trailing_paren(fix_unbalanced_paren(entities, text), text)


# --- 3) Nhân bản entity sang các lần lặp lại y hệt trong tài liệu ----------
def _is_word_char(ch):
    """Kiểm tra ranh giới từ KHÔNG dùng regex \\b (tránh bug NFD Unicode đã
    gặp trước đây với tiếng Việt có dấu) - dựa trên unicodedata category."""
    if ch == "":
        return False
    return unicodedata.category(ch)[0] in ("L", "M", "N")


def _norm_text(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def _is_propagation_safe(entity_text, entity_type):
    """Ngưỡng an toàn để tránh nhân bản từ ngắn/mơ hồ (đo thật thấy các từ
    đơn ngắn như 'bệnh', 'chụp', 'huyết' gây thêm DỰ ĐOÁN THỪA khi nhân bản
    vô tội vạ - xem chi tiết ở docstring đầu file)."""
    n = _norm_text(entity_text)
    if " " in n:
        return len(n) >= 6
    if entity_type == "THUỐC":
        return len(n) >= 5
    return len(n) >= 8


def propagate_duplicate_mentions(entities, text):
    """Với mỗi entity đã có, tìm các đoạn text TRÙNG KHỚP CHÍNH XÁC (không
    phân biệt hoa/thường, có kiểm tra ranh giới từ) ở NƠI KHÁC trong tài
    liệu mà CHƯA có entity nào (bất kỳ type) che phủ -> nhân bản entity đó
    sang vị trí mới, cùng type. Chỉ áp dụng cho entity qua được
    _is_propagation_safe() (xem docstring đầu file để biết ngưỡng + số đo
    thật). Trả về (new_entities, added) - added chỉ để log/kiểm tra."""
    text_lower = text.lower()
    seen_pairs = set()
    new_entities = list(entities)
    added = []
    existing_spans = [tuple(e["position"]) for e in entities]

    for ent in entities:
        etext = ent["text"]
        key = (_norm_text(etext), ent["type"])
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        if not _is_propagation_safe(etext, ent["type"]):
            continue
        needle = etext.lower()
        start = 0
        while True:
            idx = text_lower.find(needle, start)
            if idx == -1:
                break
            end = idx + len(needle)
            start = idx + 1
            before_ok = not _is_word_char(text[idx - 1]) if idx > 0 else True
            after_ok = not _is_word_char(text[end]) if end < len(text) else True
            if not (before_ok and after_ok):
                continue
            if any(_overlaps(idx, end, es, ee) for es, ee in existing_spans):
                continue
            new_ent = dict(ent)
            new_ent["position"] = [idx, end]
            new_ent["text"] = text[idx:end]
            new_entities.append(new_ent)
            existing_spans.append((idx, end))
            added.append(new_ent)
    return new_entities, added


def postprocess_entities(text, entities, apply_propagate=False):
    """Áp dụng đúng thứ tự: lọc out-of-schema TRƯỚC (dựa trên vị trí model
    đã đoán, chưa bị mở rộng), rồi sửa ngoặc mở dở dang (rule (a) - rule ĐÃ
    ĐO LÀ AN TOÀN), rồi (nếu apply_propagate=True) nhân bản các lần lặp lại
    y hệt (rule 3 - giảm BỎ SÓT, đã đo có đánh đổi nhỏ về DỰ ĐOÁN THỪA, xem
    docstring đầu file). KHÔNG gọi extend_trailing_paren (rule (b)) mặc
    định - đã đo thấy net negative, chỉ dùng khi thử nghiệm riêng và đo lại.
    Trả về (final_entities, dropped_entities) - dropped chỉ để log/kiểm
    tra, không dùng tiếp."""
    kept, dropped = filter_out_of_schema(entities, text)
    final = fix_unbalanced_paren(kept, text)
    final = extend_drug_dosage(final, text)
    final = truncate_at_newline(final, text)
    if apply_propagate:
        final, _added = propagate_duplicate_mentions(final, text)
    return final, dropped


def main():
    if not os.path.isdir(RAW_PRED_DIR):
        print(f"LỖI: không tìm thấy '{RAW_PRED_DIR}' - chạy layer2_export_phobert.py trước.")
        return
    if not os.path.isdir(INPUT_TEXT_DIR):
        print(f"LỖI: không tìm thấy '{INPUT_TEXT_DIR}'.")
        return

    os.makedirs(CLEAN_OUTPUT_DIR, exist_ok=True)
    json_files = sorted(f for f in os.listdir(RAW_PRED_DIR) if f.endswith(".json"))
    print(f"Hậu xử lý {len(json_files)} file từ {RAW_PRED_DIR} -> {CLEAN_OUTPUT_DIR}")

    print(f"Rule 3 (propagate_duplicate_mentions): "
          f"{'BẬT' if APPLY_PROPAGATE else 'TẮT'} (APPLY_PROPAGATE ở đầu file)")

    total_dropped, total_added = 0, 0
    for fname in json_files:
        txt_path = os.path.join(INPUT_TEXT_DIR, fname.replace(".json", ".txt"))
        if not os.path.isfile(txt_path):
            print(f"  {fname}: CẢNH BÁO không tìm thấy text gốc tương ứng '{txt_path}' - bỏ qua.")
            continue
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()
        entities = json.load(open(os.path.join(RAW_PRED_DIR, fname), encoding="utf-8"))

        n_before = len(entities)
        final, dropped = postprocess_entities(text, entities, apply_propagate=APPLY_PROPAGATE)
        total_dropped += len(dropped)
        total_added += len(final) - (n_before - len(dropped))

        with open(os.path.join(CLEAN_OUTPUT_DIR, fname), "w", encoding="utf-8") as f:
            json.dump(final, f, ensure_ascii=False, indent=2)

    print(f"\nXong. Tổng: {total_dropped} entity bị loại (out-of-schema), "
          f"{total_added} entity được thêm mới (nhân bản, nếu bật rule 3).")
    print(f"Kết quả sạch tại {CLEAN_OUTPUT_DIR}/ - RAW_PRED_DIR gốc không bị đụng tới.")


if __name__ == "__main__":
    main()
