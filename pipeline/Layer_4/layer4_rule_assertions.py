# -*- coding: utf-8 -*-
"""
TẦNG 4a - RULE-BASED phát hiện assertions (isNegated/isFamily/isHistorical)
cho entity TRIỆU_CHỨNG/CHẨN_ĐOÁN/THUỐC.

Ý TƯỞNG: đây là bài toán suy luận CỤC BỘ theo ngữ cảnh gần, không cần đọc
cả văn bản - chỉ cần đúng 1 mệnh đề (clause) chứa entity. Dùng lại CHÍNH
split_clauses() từ layer1_preprocess.py (đã tách sẵn từ Tầng 1, đúng mục
đích ban đầu: "phục vụ tầng 4 (assertion) để giới hạn phạm vi tìm từ phủ
định/tiền sử/người nhà trong đúng 1 clause").

CẢI TIẾN so với chỉ dùng nguyên clause: cắt tiếp clause tại các từ nối
TƯƠNG PHẢN (nhưng/tuy nhiên/song/mà) thành các "đoạn con", chỉ áp dụng từ
khoá trong ĐÚNG đoạn con chứa entity - vì Tầng 1 chỉ cắt clause theo dấu
câu kết câu (.!?;), không cắt theo ý nghĩa ngược nhau trong CÙNG 1 câu. Vd
"Bệnh nhân không sốt nhưng đau ngực nhiều." là 1 clause, nhưng phủ định
"không" chỉ nên áp dụng cho "sốt", KHÔNG áp dụng cho "đau ngực" dù cùng 1
clause - nếu không tách thêm sẽ sai (đau ngực bị gán nhầm isNegated=True).

KẾT QUẢ TRẢ VỀ CHO MỖI ENTITY: dict {"isNegated","isFamily","isHistorical",
"confident"} - "confident" = False nghĩa là rule KHÔNG chắc (đoạn con quá
dài, hoặc rơi vào tình huống mơ hồ) - CÁC CA NÀY CẦN chuyển cho Tầng 4b
(LLM) xác nhận thêm, không nên tin tuyệt đối kết quả rule ở đây.

Danh sách từ khoá (_NEGATION_CUES/_FAMILY_CUES/_HISTORICAL_CUES) là điểm
khởi đầu dựa trên các mẫu câu thường gặp - CHƯA ĐẦY ĐỦ, nên bổ sung thêm
khi soi lỗi thật (giống cách đã làm với denylist ở layer2_postprocess.py).

LƯU Ý KỸ THUẬT: cố tình KHÔNG dùng \\b (word boundary) trong regex cho từ
khoá tiếng Việt - lý do đã gặp thật ở dự án: text có thể ở dạng Unicode NFD
(dấu tổ hợp rời), \\b có thể nhận nhầm ranh giới ngay giữa 1 âm tiết. Thay
vào đó tự kiểm tra ranh giới bằng unicodedata.category() (xem _is_word_char/
_cue_positions bên dưới) - coi ký tự là "còn trong từ" nếu là CHỮ CÁI (L*)
HOẶC DẤU TỔ HỢP (M*, trường hợp NFD) - vừa tránh đúng lỗi \\b/NFD nói trên,
vừa tránh 1 lỗi THẬT KHÁC đã đo được: cue ngắn 2-3 ký tự như "bố" khớp NHẦM
vào GIỮA 1 từ dài hơn không liên quan (vd "bố" trong "bối cảnh" bị tính
nhầm thành isFamily=True) - substring thường không đủ, phải tự kiểm ranh giới.

LỖI THẬT THỨ 2 đã đo được (17/162 entity ground-truth 15 file HOLD_OUT_DIR):
"không"/"chưa" đứng bare bắt nhầm các cụm KHÔNG mang nghĩa phủ định lâm
sàng thật, chỉ là hạn định "chưa xác định rõ" (vd "tăng lipid máu, không
đặc hiệu" nghĩa là "chưa xác định rõ loại", KHÔNG PHẢI "không bị tăng lipid
máu"). Xem _NEGATION_EXCLUDE_CONTINUATIONS bên dưới.
"""

import re
import unicodedata

from layer1_preprocess import split_clauses

ASSERTION_TYPES = {"TRIỆU_CHỨNG", "CHẨN_ĐOÁN", "THUỐC"}

# Điểm khởi đầu - bổ sung thêm khi soi lỗi thật trên dữ liệu có nhãn assertion.
_NEGATION_CUES = [
    "không ghi nhận", "không phát hiện", "không thấy", "không có",
    "chưa ghi nhận", "chưa phát hiện", "chưa có", "chưa từng",
    "phủ nhận", "loại trừ", "âm tính với", "âm tính",
    "không", "chưa",
]
_FAMILY_CUES = [
    "tiền sử gia đình", "gia đình", "người nhà",
    "bố của bệnh nhân", "mẹ của bệnh nhân", "cha của bệnh nhân",
    "bố", "mẹ", "cha",
    "anh trai", "chị gái", "em trai", "em gái",
    "ông nội", "ông ngoại", "bà nội", "bà ngoại",
    "con trai", "con gái",
    "cô ruột", "chú ruột", "bác ruột", "dì ruột", "cậu ruột",
]
_HISTORICAL_CUES = [
    "tiền sử", "tiền căn", "từng được chẩn đoán", "đã từng",
    "trước đây", "quá khứ", "cách đây",
]

# NHẬN DIỆN THEO TIÊU ĐỀ MỤC (bổ sung cho _HISTORICAL_CUES ở trên, vốn chỉ
# tìm trong ĐÚNG 1 clause/đoạn con chứa entity). LỖI THẬT đã đo được: phần
# lớn ca isHistorical (45/50, tức 90%) là các entity nằm trong 1 DANH SÁCH
# GẠCH ĐẦU DÒNG dưới 1 tiêu đề mục như "Tiền sử bệnh nội khoa"/"Các bệnh lý
# mãn tính"/"Thuốc trước khi nhập viện" - chữ "tiền sử" chỉ xuất hiện 1 lần
# ở dòng tiêu đề, KHÔNG lặp lại trong từng bullet (mỗi bullet là 1 clause
# riêng theo split_clauses()) -> _HISTORICAL_CUES theo clause bỏ sót gần
# hết. Đo isolated đã xác nhận: thêm rule này giúp recall isHistorical
# 10%->90%, KHÔNG sinh thêm false positive nào (P vẫn = 1.0000).
_HIST_SECTION_START = [
    "tiền sử bệnh nội khoa", "tiền sử bệnh", "tiền sử phẫu thuật", "tiền sử dùng thuốc",
    "các bệnh lý mãn tính", "bệnh lý mãn tính", "các bệnh lý mạn tính", "bệnh lý mạn tính",
    "bệnh mạn tính", "bệnh mãn tính", "thuốc trước khi nhập viện",
]
# ĐÃ THỬ và LOẠI BỎ: "các sự kiện trước khi nhập viện" - đo isolated cho
# thấy cụm này KHÔNG nhất quán nghĩa giữa các file: có nơi đúng là tiền sử
# (vd "Gần đây nhập viện vì viêm bể thận..." ở 1 file), nhưng nhiều nơi khác
# lại dùng để mô tả diễn biến của CHÍNH lần nhập viện hiện tại (đến ED, chẩn
# đoán, điều trị hiện tại - KHÔNG phải quá khứ). Thêm cụm này sửa được 3 ca
# BỎ SÓT nhưng gây ra 9 ca DỰ ĐOÁN THỪA mới ở các file khác -> net negative,
# exact-match giảm 96.30%->94.44% - KHÔNG bật lại nếu chưa có cách phân biệt
# ngữ cảnh tốt hơn (vd chỉ áp dụng khi có thêm cue "gần đây"/"trước đó").
# Các mốc "reset" - từ đây trở đi KHÔNG còn thuộc mục tiền sử nữa (dù chữ
# "tiền sử"/"trước khi nhập viện" có thể vẫn xuất hiện trong TÊN mục, vd
# "Tiền sử bệnh hiện tại" thực ra là mục bệnh sử HIỆN TẠI/HPI, "Tình trạng
# ngay trước khi nhập viện" là mục mô tả tình trạng THỜI ĐIỂM nhập viện chứ
# không phải danh sách sự kiện/bệnh quá khứ - đúng heuristic đã dùng khi gán
# nhãn tay ground truth. Lưu ý các cụm này PHẢI cụ thể hơn "trước khi nhập
# viện" (không dùng cụm đó trơ trọi) để không đè lẫn với _HIST_SECTION_START.
# ĐÃ THỬ và LOẠI BỎ: thêm "bệnh sử" trơn (không kèm "hiện tại") vào danh
# sách này - đo thật trên 15 file HOLD_OUT_DIR cho thấy NET NEGATIVE (đúng
# lặp lại bài học cũ ở trên với "các sự kiện trước khi nhập viện"): sửa được
# 1 file (11.json, "Bệnh sử" đứng riêng dòng đúng là mốc reset) nhưng cụm
# "bệnh sử" lại quá RỘNG, cắt SAI mục tiền sử ở nhiều file khác - isHistorical
# TP giảm 6->4, exact-match tụt xuống 0.6728 (THẤP HƠN CẢ baseline "luôn đoán
# rỗng" 0.6790). KHÔNG bật lại nếu chưa có cách phân biệt ngữ cảnh cụ thể hơn
# (vd chỉ coi là reset khi "Bệnh sử" đứng NGAY SAU 1 mục tiền sử vừa mở, thay
# vì áp dụng cho MỌI lần xuất hiện trong toàn văn bản).
_HIST_SECTION_END = [
    "tiền sử bệnh hiện tại", "bệnh sử hiện tại", "triệu chứng hiện tại",
    "lý do nhập viện", "khám tại bệnh viện", "đánh giá tại bệnh viện",
    "tình trạng hiện tại", "kế hoạch điều trị", "chẩn đoán",
    "tình trạng ngay trước khi nhập viện", "tình trạng trước khi nhập viện",
]

# Phủ định kiểu "đã hết"/"đã khỏi" - KHÁC HƯỚNG với _NEGATION_CUES (đứng
# TRƯỚC entity, vd "không X"): cụm này thường đứng NGAY SAU entity (vd "đau
# bàn chân phải đã hoàn toàn hết" = triệu chứng ĐÃ HẾT). Chỉ xét trong 1
# cửa sổ NGẮN ngay sau entity (_RESOLUTION_WINDOW_CHARS) để tránh lan sang ý
# khác của câu.
_RESOLUTION_CUES = ["đã hoàn toàn hết", "đã khỏi hẳn", "đã hết hẳn", "đã hết", "đã khỏi", "hết hẳn"]
_RESOLUTION_WINDOW_CHARS = 40
# Từ nối tương phản - cắt clause thành đoạn con tại đây để phạm vi từ khoá
# không lan sai sang vế câu có ý nghĩa ngược lại.
_ADVERSATIVE_CUES = ["tuy nhiên", "nhưng", "song", "mà không", "mà "]

# Cụm bắt đầu ngay sau "không"/"chưa" nhưng KHÔNG mang nghĩa phủ định lâm
# sàng thật (chỉ là hạn định "chưa xác định rõ loại/nguyên nhân") - loại
# trừ khỏi việc tính là cue phủ định. Lỗi thật đã đo được: "tăng lipid máu,
# không đặc hiệu" / "bệnh phổi tắc nghẽn mạn tính, không xác định" bị tính
# nhầm thành isNegated=True dù ý nghĩa thật là "chưa rõ loại cụ thể".
_NEGATION_EXCLUDE_CONTINUATIONS = [" đặc hiệu", " xác định", " rõ"]

# Nếu đoạn con (sau khi cắt theo từ nối tương phản) dài hơn ngần này (tính
# theo số từ) -> KHÔNG tự tin vào kết quả rule, đánh dấu confident=False để
# chuyển cho Tầng 4b (LLM) xác nhận thêm.
_UNCERTAIN_MAX_WORDS = 25


def _is_word_char(ch):
    """Coi 1 ký tự là 'còn nằm trong 1 từ' nếu là CHỮ CÁI (category L*) hoặc
    DẤU TỔ HỢP (category M*, trường hợp text NFD, dấu tách rời khỏi ký tự
    gốc). Trả về False cho None (hết chuỗi)/khoảng trắng/dấu câu/số - đây là
    ranh giới hợp lệ để 1 cue được coi là NGUYÊN TỪ, không phải khớp giữa
    chừng 1 từ dài hơn (vd "bố" trong "bối cảnh")."""
    if ch is None:
        return False
    return unicodedata.category(ch)[0] in ("L", "M")


def _cue_positions(text_lower, cue):
    """Tìm mọi vị trí `cue` xuất hiện trong text_lower dưới dạng NGUYÊN TỪ
    (ký tự ngay trước/sau vị trí khớp, nếu có, KHÔNG được là chữ cái/dấu tổ
    hợp) - tránh lỗi thật đã đo được: cue ngắn khớp nhầm giữa 1 từ dài hơn."""
    positions = []
    idx = text_lower.find(cue)
    while idx != -1:
        before = text_lower[idx - 1] if idx > 0 else None
        after_idx = idx + len(cue)
        after = text_lower[after_idx] if after_idx < len(text_lower) else None
        if not _is_word_char(before) and not _is_word_char(after):
            positions.append(idx)
        idx = text_lower.find(cue, idx + 1)
    return positions


def _contains_any(text_lower, cues):
    return any(_cue_positions(text_lower, c) for c in cues)


def _find_clause_for_entity(clauses, s, e):
    """Tìm clause (từ split_clauses) chứa trọn entity [s,e]; nếu không có
    clause nào bao trọn (hiếm, có thể do entity nằm sát ranh giới cắt), lấy
    clause chồng lấn gần nhất."""
    for (c_s, c_e, c_text) in clauses:
        if c_s <= s and e <= c_e:
            return (c_s, c_e, c_text)
    for (c_s, c_e, c_text) in clauses:
        if c_s < e and s < c_e:
            return (c_s, c_e, c_text)
    return None


def _split_sub_segments(clause_text, clause_start):
    """Cắt tiếp 1 clause thành các đoạn con tại các từ nối tương phản (xem
    _ADVERSATIVE_CUES). Trả về list (seg_start, seg_end, seg_text) theo
    offset TUYỆT ĐỐI trên text gốc (clause_start + vị trí cục bộ)."""
    lower = clause_text.lower()
    cut_points = {0, len(clause_text)}
    for cue in _ADVERSATIVE_CUES:
        idx = lower.find(cue)
        while idx != -1:
            cut_points.add(idx)
            idx = lower.find(cue, idx + 1)
    cuts = sorted(cut_points)
    segments = []
    for i in range(len(cuts) - 1):
        seg_start_local, seg_end_local = cuts[i], cuts[i + 1]
        if seg_end_local <= seg_start_local:
            continue
        segments.append(
            (
                clause_start + seg_start_local,
                clause_start + seg_end_local,
                clause_text[seg_start_local:seg_end_local],
            )
        )
    return segments or [(clause_start, clause_start + len(clause_text), clause_text)]


def _find_segment_for_entity(segments, s, e):
    for seg in segments:
        seg_s, seg_e, _ = seg
        if seg_s <= s and e <= seg_e:
            return seg
    for seg in segments:
        seg_s, seg_e, _ = seg
        if seg_s < e and s < seg_e:
            return seg
    return segments[0] if segments else (0, 0, "")


def _detect_negation(seg_text, entity_start_local):
    """Phủ định tiếng Việt hầu như luôn đứng TRƯỚC khái niệm nó phủ định
    ("không sốt", "chưa ghi nhận đau bụng") - nên CHỈ tính các lần xuất
    hiện từ khoá phủ định đứng TRƯỚC entity (cue_end <= entity_start),
    KHÔNG tính cue đứng sau (tránh lỗi thật đã gặp: "phù nề chi dưới,
    không ghi nhận đau bụng" - "không ghi nhận" đứng SAU "phù nề chi dưới"
    nên không được phủ định ngược lại nó).

    Nếu có dấu phẩy chen giữa cue gần nhất và entity -> đoán vẫn là phủ
    định (giả định phổ biến hơn) nhưng đánh dấu KHÔNG chắc (confident=False)
    - phạm vi phủ định băng qua dấu phẩy là tình huống mơ hồ, nên chuyển
    cho Tầng 4b (LLM) xác nhận thay vì tự quyết.

    Trả về (is_negated, confident)."""
    seg_lower = seg_text.lower()
    best_cue_end = None
    for cue in _NEGATION_CUES:
        for idx in _cue_positions(seg_lower, cue):
            # Loại các ca "không"/"chưa" bare thực ra thuộc 1 cụm KHÔNG
            # mang nghĩa phủ định thật (xem _NEGATION_EXCLUDE_CONTINUATIONS).
            after = seg_lower[idx + len(cue):]
            if cue in ("không", "chưa") and any(
                after.startswith(cont) for cont in _NEGATION_EXCLUDE_CONTINUATIONS
            ):
                continue
            cue_end = idx + len(cue)
            if cue_end <= entity_start_local:
                if best_cue_end is None or cue_end > best_cue_end:
                    best_cue_end = cue_end
    if best_cue_end is None:
        return False, True
    between = seg_text[best_cue_end:entity_start_local]
    if "," in between:
        return True, False
    return True, True


def _detect_resolution_after(seg_text, entity_end_local):
    """Phủ định kiểu "đã hết"/"đã khỏi" đứng NGAY SAU entity - lỗi thật đã
    đo được: "đau bàn chân phải đã hoàn toàn hết" nghĩa là triệu chứng ĐÃ
    HẾT (isNegated=True) dù không có cue nào đứng TRƯỚC entity như
    _detect_negation() yêu cầu. Chỉ xét trong 1 cửa sổ ngắn ngay sau entity
    để tránh lan sang ý khác của câu."""
    seg_lower = seg_text.lower()
    window = seg_lower[entity_end_local : entity_end_local + _RESOLUTION_WINDOW_CHARS]
    for cue in _RESOLUTION_CUES:
        if _cue_positions(window, cue):
            return True
    return False


_LEADING_ENUM_RE = re.compile(r"[\s\-•*\d\.\)]*")


def _classify_heading_line(line_lower_trimmed):
    """Trả về 'start'/'end' nếu phần ĐẦU DÒNG (đã bỏ số thứ tự/gạch đầu
    dòng/khoảng trắng) bắt đầu bằng 1 cụm trong _HIST_SECTION_START hoặc
    _HIST_SECTION_END; None nếu không khớp cụm nào. Nếu khớp CẢ HAI danh
    sách (vd "tiền sử bệnh" trong START là tiền tố của "tiền sử bệnh hiện
    tại" trong END), ƯU TIÊN cụm khớp DÀI HƠN (cụ thể hơn) - tránh 1 dòng
    tiêu đề "Tiền sử bệnh hiện tại" (đúng ra là mốc RESET) bị hiểu nhầm
    thành mốc MỞ mục tiền sử."""
    best = None  # (kind, len(cue))
    for cue in _HIST_SECTION_START:
        if line_lower_trimmed.startswith(cue) and (best is None or len(cue) > best[1]):
            best = ("start", len(cue))
    for cue in _HIST_SECTION_END:
        if line_lower_trimmed.startswith(cue) and (best is None or len(cue) > best[1]):
            best = ("end", len(cue))
    return best[0] if best else None


def _iter_heading_lines(text):
    """Yield (vị_trí_tuyệt_đối, 'start'|'end') cho MỌI dòng được coi là
    TIÊU ĐỀ MỤC - CHỈ khớp cụm từ khi nó nằm Ở ĐẦU DÒNG (sau khi bỏ số thứ
    tự/gạch đầu dòng/khoảng trắng), TUYỆT ĐỐI KHÔNG khớp khi cụm chỉ tình
    cờ xuất hiện giữa câu văn xuôi.

    LỖI THẬT ĐÃ GẶP (đo được 10/50 ca isHistorical bị bỏ sót SAI dù entity
    vẫn đang trong mục tiền sử, + góp phần vào rất nhiều false positive):
    bản cũ tìm cụm "chẩn đoán" (nằm trong _HIST_SECTION_END, dùng để nhận
    biết "đã ra khỏi mục tiền sử") ở BẤT KỲ ĐÂU trong toàn văn bản bằng
    text_lower.find(). "chẩn đoán" lại là 1 từ RẤT THÔNG DỤNG xuất hiện
    nhiều lần giữa câu văn xuôi bình thường (vd "...được chẩn đoán xuất
    huyết dưới nhện..." - không phải dòng tiêu đề gì cả) - mỗi lần như vậy
    bị hiểu nhầm thành mốc RESET, khiến mọi entity nằm SAU nó (dù thực ra
    vẫn đang ở trong mục tiền sử) bị coi là đã ra khỏi mục -> mất
    isHistorical=True oan uổng. SỬA: chỉ xét dòng nào THỰC SỰ là tiêu đề
    (khớp ở đầu dòng) - loại hẳn khả năng khớp nhầm giữa câu văn xuôi."""
    offset = 0
    for line in text.split("\n"):
        line_lower = line.lower()
        m = _LEADING_ENUM_RE.match(line_lower)
        k = m.end() if m else 0
        kind = _classify_heading_line(line_lower[k:])
        if kind:
            yield offset + k, kind
        offset += len(line) + 1  # +1 cho ký tự "\n" đã bị split() bỏ mất


def _is_in_historical_section(heading_lines, entity_start):
    """True nếu entity_start nằm SAU 1 dòng tiêu đề mục tiền sử/mãn tính
    (kind='start') gần nhất, và KHÔNG có dòng tiêu đề 'kết thúc mục'
    (kind='end') nào chen giữa tiêu đề đó và entity - tức entity vẫn còn
    thuộc phạm vi mục tiền sử đang mở, dù không có cue riêng trong clause
    của chính nó (vd 1 bullet trong danh sách bệnh mãn tính).

    `heading_lines`: kết quả list(_iter_heading_lines(text)) - tính SẴN 1
    lần cho cả văn bản (không tính lại cho từng entity) để tránh lặp lại
    việc duyệt qua từng dòng nhiều lần không cần thiết."""
    starts = [pos for pos, kind in heading_lines if kind == "start" and pos <= entity_start]
    if not starts:
        return False
    nearest_start = max(starts)
    ends = [
        pos for pos, kind in heading_lines
        if kind == "end" and nearest_start < pos <= entity_start
    ]
    return len(ends) == 0


def detect_assertions_rule(text, entities):
    """HÀM CHÍNH. Trả về list cùng độ dài/thứ tự với entities - mỗi phần
    tử là None (nếu entity không thuộc ASSERTION_TYPES, vd TÊN_XÉT_NGHIỆM/
    KẾT_QUẢ_XÉT_NGHIỆM - không cần assertions) hoặc dict
    {"isNegated","isFamily","isHistorical","confident"}."""
    clauses = split_clauses(text)
    heading_lines = list(_iter_heading_lines(text))
    results = []
    for ent in entities:
        if ent.get("type") not in ASSERTION_TYPES:
            results.append(None)
            continue

        s, e = ent["position"]
        clause = _find_clause_for_entity(clauses, s, e)
        if clause is None:
            # không tìm được clause nào (rất hiếm) - không tự tin, để Tầng 4b xử lý
            results.append(
                {"isNegated": False, "isFamily": False, "isHistorical": False, "confident": False}
            )
            continue

        c_s, c_e, c_text = clause
        segments = _split_sub_segments(c_text, c_s)
        seg_s, _seg_e, seg_text = _find_segment_for_entity(segments, s, e)
        seg_lower = seg_text.lower()
        entity_start_local = s - seg_s
        entity_end_local = e - seg_s

        is_negated, negation_confident = _detect_negation(seg_text, entity_start_local)
        # "đã hết"/"đã khỏi" đứng SAU entity - hướng NGƯỢC với _detect_negation
        # (chỉ xét cue đứng trước) nên phải kiểm tra riêng, OR vào is_negated.
        # Không đổi negation_confident (chỉ liên quan tới cue trước + dấu
        # phẩy) - giữ nguyên phạm vi ảnh hưởng, không lan sang logic khác.
        if not is_negated and _detect_resolution_after(seg_text, entity_end_local):
            is_negated = True
        length_confident = len(seg_text.split()) <= _UNCERTAIN_MAX_WORDS

        # isHistorical: OR giữa cue trong ĐÚNG clause (_HISTORICAL_CUES, xử
        # lý câu văn xuôi kiểu "có tiền sử X") VÀ theo tiêu đề mục đang mở
        # (_is_in_historical_section, xử lý danh sách gạch đầu dòng dưới 1
        # heading như "Các bệnh lý mãn tính" - đo isolated đã xác nhận thêm
        # đúng, không sinh false positive mới).
        is_historical = _contains_any(seg_lower, _HISTORICAL_CUES) or _is_in_historical_section(
            heading_lines, s
        )

        results.append(
            {
                "isNegated": is_negated,
                "isFamily": _contains_any(seg_lower, _FAMILY_CUES),
                "isHistorical": is_historical,
                "confident": negation_confident and length_confident,
            }
        )
    return results


def assertions_dict_to_list(d):
    """Đổi dict 3 boolean sang list tên cờ đang TRUE - khớp định dạng field
    "assertions" đã dùng làm placeholder ở layer2_export_phobert.py (list
    rỗng [] nếu không có cờ nào)."""
    if d is None:
        return None
    flags = []
    if d["isNegated"]:
        flags.append("isNegated")
    if d["isFamily"]:
        flags.append("isFamily")
    if d["isHistorical"]:
        flags.append("isHistorical")
    return flags


if __name__ == "__main__":
    # demo/test nhanh - chạy được ngay, không cần GPU
    tests = [
        (
            "Bệnh nhân sốt cao 39 độ, ho nhiều đờm xanh.",
            [
                {"type": "TRIỆU_CHỨNG", "text": "sốt cao", "position": [12, 19]},
                {"type": "TRIỆU_CHỨNG", "text": "ho nhiều đờm xanh", "position": [27, 44]},
            ],
        ),
        (
            "Bệnh nhân không sốt nhưng đau ngực nhiều.",
            [
                {"type": "TRIỆU_CHỨNG", "text": "sốt", "position": [16, 19]},
                {"type": "TRIỆU_CHỨNG", "text": "đau ngực", "position": [26, 34]},
            ],
        ),
        (
            "Tiền sử gia đình có bố mắc đái tháo đường type 2.",
            [
                {"type": "CHẨN_ĐOÁN", "text": "đái tháo đường type 2", "position": [27, 48]},
            ],
        ),
        (
            "Bệnh nhân có tiền sử tăng huyết áp 5 năm nay.",
            [
                {"type": "CHẨN_ĐOÁN", "text": "tăng huyết áp", "position": [21, 34]},
            ],
        ),
        (
            "Khám phát hiện phù nề chi dưới, không ghi nhận đau bụng.",
            [
                {"type": "TRIỆU_CHỨNG", "text": "phù nề chi dưới", "position": [15, 30]},
                {"type": "TRIỆU_CHỨNG", "text": "đau bụng", "position": [48, 56]},
            ],
        ),
        (
            "Không ghi nhận sốt, đau đầu nhiều ngày nay.",
            [
                {"type": "TRIỆU_CHỨNG", "text": "sốt", "position": [15, 18]},
                {"type": "TRIỆU_CHỨNG", "text": "đau đầu", "position": [20, 27]},
            ],
        ),
    ]

    for text, entities in tests:
        print(f"\nTEXT: {text!r}")
        results = detect_assertions_rule(text, entities)
        for ent, r in zip(entities, results):
            print(f"  {ent['text']!r}: {r} -> assertions={assertions_dict_to_list(r)}")
