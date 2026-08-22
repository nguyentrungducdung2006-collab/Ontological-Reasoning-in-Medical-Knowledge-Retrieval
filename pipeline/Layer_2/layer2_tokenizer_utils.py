# -*- coding: utf-8 -*-
"""
TẦNG 2 - Tiện ích tách TỪ (word-level) cho PhoBERT, thay cho tokenizer
âm tiết (syllable-level) đang dùng với vihealthbert.

VÌ SAO CẦN FILE NÀY (không dùng thẳng pyvi.ViTokenizer.tokenize()):
  PhoBERT cần input đã TÁCH TỪ tiếng Việt (từ ghép nhiều âm tiết nối bằng
  "_", vd "chẩn_đoán") để giảm số subword/entity - đây là lý do kỹ thuật
  chính để đổi sang PhoBERT (đã kiểm chứng: các thuật ngữ y khoa đa âm tiết
  như "chẩn_đoán", "thực_quản", "thượng_vị", "bạch_cầu" được pyvi gộp đúng
  thành 1 từ). NHƯNG pyvi.tokenize() có 3 vấn đề khiến không thể dùng trực
  tiếp cho bài toán cần giữ vị trí ký tự chính xác:

  1. Không trả về vị trí (offset) trên text gốc - chỉ trả về 1 chuỗi mới.
  2. Tự ý gộp nhiều khoảng trắng liên tiếp thành 1, cắt bỏ khoảng trắng đầu
     dòng - nếu chỉ đếm ký tự theo string mới sẽ lệch hoàn toàn so với text
     gốc.
  3. Tự chuẩn hoá Unicode về NFC nội bộ - với 20/100 file input BTC có
     Unicode dạng NFD (dấu tổ hợp rời), so khớp ký tự đơn lẻ sẽ lệch.
  4. Tách vụn các chuỗi ký hiệu/số liền nhau nhiều hơn mức cần thiết - đã
     kiểm chứng thật: chuỗi che tên thuốc "*******" (30/100 file input BTC
     có hiện tượng này) bị tách thành 7 token "*" riêng lẻ; đơn vị thuốc
     "MG/ML" bị tách thành 3 token ("MG","/","ML") - tệ hơn cả tokenizer
     âm tiết cũ (vốn giữ nguyên các chuỗi này làm 1 token).

  File này giải quyết cả 4 vấn đề trên: dùng pyvi CHỈ để lấy quyết định
  "âm tiết nào nên ghép với nhau", rồi tự ánh xạ lại chính xác 100% vị trí
  ký tự trên text GỐC (đã test trên toàn bộ 100 file input thật của BTC,
  0 lỗi lệch vị trí), đồng thời gộp lại các chuỗi ký hiệu/số bị pyvi tách
  vụn về đúng 1 token như tokenizer âm tiết cũ.

Cài đặt: pip install pyvi
"""

import re
import unicodedata

from pyvi import ViTokenizer

# Các dấu câu "cứng" - luôn là 1 token riêng, không bao giờ bị gộp vào chuỗi
# ký hiệu bên cạnh (giống tokenizer âm tiết cũ của dự án).
_HARD_PUNCT = set(',.;:!?()[]"\'…')


def _build_clusters(text):
    """Gom mỗi ký tự cơ sở + các dấu thanh/dấu mũ tổ hợp (combining marks) đi
    kèm ngay sau nó thành 1 "cluster", bỏ qua khoảng trắng. Trả về list
    (start, end, nfc_form) - nfc_form chỉ dùng để SO KHỚP nội bộ với output
    của pyvi (đã tự NFC-normalize), KHÔNG dùng để thay đổi text gốc.
    """
    clusters = []
    i, n = 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        start = i
        i += 1
        while i < n and unicodedata.combining(text[i]) != 0:
            i += 1
        clusters.append((start, i, unicodedata.normalize("NFC", text[start:i])))
    return clusters


def _align_pyvi_words(text):
    """Chạy pyvi lấy quyết định tách/ghép từ, rồi ánh xạ lại chính xác vị
    trí ký tự trên text GỐC. Trả về list [start, end] (chưa gộp chuỗi ký
    hiệu - xem merge_atomic_runs bên dưới)."""
    seg = ViTokenizer.tokenize(text)
    clusters = _build_clusters(text)
    words, k, pos, cur = [], 0, 0, None
    for c in seg:
        if c.isspace():
            if cur is not None:
                words.append([clusters[cur][0], clusters[k - 1][1]])
                cur = None
            continue
        if c == "_":
            continue
        nfc_text = clusters[k][2]
        if nfc_text[pos] != c:
            raise ValueError(
                f"Lệch alignment pyvi tại cluster {k} "
                f"({nfc_text!r} vs ký tự seg {c!r}) - kiểm tra lại text đầu vào."
            )
        if cur is None:
            cur = k
        pos += 1
        if pos >= len(nfc_text):
            k += 1
            pos = 0
    if cur is not None:
        words.append([clusters[cur][0], clusters[k - 1][1]])
    return words


def _is_pure_symbol_run(s, ch):
    return len(s) > 0 and all(c == ch for c in s)


def _merge_atomic_runs(text, words):
    """Gộp lại các token bị pyvi tách vụn dù KHÔNG có khoảng trắng ngăn cách
    trong text gốc (vd "MG","/","ML" -> "MG/ML"), trừ 2 trường hợp KHÔNG
    gộp:
      - Dấu câu cứng (,.;:!?()[]"'…) - luôn tách riêng.
      - Chuỗi ký tự "*" (che tên thuốc) - chỉ gộp với "*" khác, KHÔNG gộp
        với chữ/số bên cạnh (đã gặp thật: có file redact dính liền 1 ký tự
        thường ngay sau, vd "****e" - nếu gộp sẽ làm sai lệch entity THUỐC).
    """
    merged = []
    for w in words:
        cur_text = text[w[0]:w[1]]
        if merged and merged[-1][1] == w[0]:
            prev_text = text[merged[-1][0]:merged[-1][1]]
            prev_star = _is_pure_symbol_run(prev_text, "*")
            cur_star = _is_pure_symbol_run(cur_text, "*")
            if prev_star or cur_star:
                if prev_star and cur_star:
                    merged[-1][1] = w[1]
                    continue
                merged.append(list(w))
                continue
            if (
                prev_text not in _HARD_PUNCT
                and cur_text not in _HARD_PUNCT
                and not (prev_text.isalpha() and cur_text.isalpha())
            ):
                merged[-1][1] = w[1]
                continue
        merged.append(list(w))
    return merged


def _split_off_hard_punct(text, words):
    """pyvi có 1 quirk thật (đã kiểm chứng): dấu câu cứng đứng ngay CUỐI 1
    chuỗi không có khoảng trắng theo sau (thường gặp ở cuối câu/cuối văn
    bản, vd "...MG/ML.") bị pyvi gộp dính vào từ trước đó thay vì tách
    riêng như bình thường. Hàm này tách lại mọi dấu câu cứng dính ở ĐẦU
    hoặc CUỐI mỗi token thành token riêng, để không làm "rớt" dấu câu vào
    entity (ảnh hưởng WER nếu ground truth không tính dấu câu vào entity)."""
    out = []
    for (s, e) in words:
        while s < e and text[s] in _HARD_PUNCT:
            out.append([s, s + 1])
            s += 1
        tail = []
        while e > s and text[e - 1] in _HARD_PUNCT:
            tail.append([e - 1, e])
            e -= 1
        if e > s:
            out.append([s, e])
        out.extend(reversed(tail))
    return out


# Chuỗi ký tự "_" liên tiếp có sẵn trong text GỐC (vd chỗ trống điền tay
# kiểu "Ngày: ___/___/______" - đã gặp thật ở 1 file trong bộ 100 file mới
# gộp, gây crash). Đây LÀ vấn đề khác với "*" ở trên: pyvi dùng CHÍNH ký
# tự "_" làm ký hiệu nối âm tiết khi ghép từ nội bộ (vd "chẩn_đoán"), nên
# nếu text gốc đã có sẵn "_" thì không thể phân biệt "_" nào là do pyvi tự
# thêm, "_" nào có sẵn trong text - _align_pyvi_words sẽ lệch alignment
# (lỗi thật: "Lệch alignment pyvi tại cluster ... ('_' vs ký tự seg ...)").
_UNDERSCORE_RUN_RE = re.compile(r"_+")


def _tokenize_segment_no_underscore(segment, base_offset):
    """Chạy đúng pipeline align+merge+split cũ trên 1 đoạn CHẮC CHẮN không
    chứa '_', rồi cộng base_offset để trả về toạ độ trên text gốc đầy đủ."""
    words = _merge_atomic_runs(segment, _align_pyvi_words(segment))
    words = _split_off_hard_punct(segment, words)
    return [(s + base_offset, e + base_offset) for (s, e) in words]


def word_tokenize_with_offsets(text):
    """HÀM CHÍNH dùng ở tầng 2. Input: 1 đoạn text GỐC (không sửa gì).
    Output: list (start, end, word_text) - word_text = text[start:end],
    đã tách đúng theo pyvi (từ ghép nhiều âm tiết tiếng Việt) nhưng KHÔNG
    bị vỡ vụn ở chuỗi ký hiệu/số, và vị trí luôn khớp CHÍNH XÁC 100% với
    text gốc truyền vào (bất biến bắt buộc của toàn dự án).

    Xử lý riêng chuỗi "_" có sẵn trong text gốc (xem _UNDERSCORE_RUN_RE ở
    trên): cắt text tại mọi chuỗi "_" liên tiếp, tokenize riêng từng đoạn
    ở giữa (không đổi hành vi so với trước với các file không có "_"), rồi
    chèn lại mỗi chuỗi "_" như 1 token nguyên khối - cùng cách tiếp cận đã
    dùng với chuỗi "*" che tên thuốc.
    """
    runs = list(_UNDERSCORE_RUN_RE.finditer(text))
    if not runs:
        words = _merge_atomic_runs(text, _align_pyvi_words(text))
        words = _split_off_hard_punct(text, words)
        return [(s, e, text[s:e]) for (s, e) in words]

    all_words = []
    cursor = 0
    for m in runs:
        seg_start, seg_end = m.start(), m.end()
        if seg_start > cursor:
            all_words.extend(_tokenize_segment_no_underscore(text[cursor:seg_start], cursor))
        all_words.append((seg_start, seg_end))
        cursor = seg_end
    if cursor < len(text):
        all_words.extend(_tokenize_segment_no_underscore(text[cursor:], cursor))

    all_words.sort(key=lambda w: w[0])
    return [(s, e, text[s:e]) for (s, e) in all_words]


if __name__ == "__main__":
    # demo nhanh
    demo = (
        "Bệnh nhân được chẩn đoán mắc bệnh trào ngược dạ dày - thực quản, "
        "dùng Chlorpheniramine 0.4 MG/ML, thuốc kháng sinh nhóm ***********."
    )
    for s, e, t in word_tokenize_with_offsets(demo):
        print(f"[{s},{e}]", repr(t))
