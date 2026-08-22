# -*- coding: utf-8 -*-
"""
TẦNG 4 - PIPELINE gộp Tầng 4a (rule-based, nhanh, xử lý đa số ca) + Tầng 4b
(LLM xác nhận/bổ sung cho ca rule không chắc).

LUỒNG XỬ LÝ:
  1. Chạy detect_assertions_rule() cho MỌI entity TRIỆU_CHỨNG/CHẨN_ĐOÁN/
     THUỐC - rule nhanh, xác định, xử lý được đa số ca thường gặp.
  2. Với các ca rule đánh dấu confident=False (mơ hồ - đoạn con quá dài,
     hoặc phủ định băng qua dấu phẩy...), gom lại thành batch NHỎ (<=
     BATCH_SIZE trong layer4_llm_assertions.py) kèm ngữ cảnh (đoạn con Tầng
     4a đã xác định), gọi Tầng 4b xác nhận qua constrained JSON decoding.
  3. Kết quả Tầng 4b (nếu lấy được hợp lệ) GHI ĐÈ kết quả rule cho đúng ca
     đó; nếu Tầng 4b cũng không lấy được kết quả hợp lệ (hết retry) ->
     GIỮ NGUYÊN kết quả rule (dù không chắc, còn hơn không có gì) và đánh
     dấu rõ trong log để biết tỉ lệ này cao hay thấp.

Entity KHÔNG thuộc 3 loại cần assertions (TÊN_XÉT_NGHIỆM/KẾT_QUẢ_XÉT_NGHIỆM)
được giữ nguyên, không thêm field "assertions".

Cần: layer1_preprocess.py, layer4_rule_assertions.py, layer4_llm_assertions.py
cùng thư mục. Đã test cơ chế gọi LLM riêng bằng layer4_test_llm_call.py
TRƯỚC khi dùng file này (khuyến nghị bắt buộc, xem docstring 2 file đó).
"""

from layer4_llm_assertions import confirm_assertions_llm
from layer4_rule_assertions import (
    ASSERTION_TYPES,
    _find_clause_for_entity,
    _find_segment_for_entity,
    _split_sub_segments,
    assertions_dict_to_list,
    detect_assertions_rule,
)
from layer1_preprocess import split_clauses


def _get_context_segment(text, clauses, entity):
    """Lấy lại ĐÚNG đoạn con (sub-segment) Tầng 4a đã dùng để quyết định -
    dùng làm ngữ cảnh gửi cho Tầng 4b, để LLM thấy đúng phạm vi rule đã xét
    (không đưa cả văn bản gốc vào, giữ prompt ngắn/tập trung)."""
    s, e = entity["position"]
    clause = _find_clause_for_entity(clauses, s, e)
    if clause is None:
        return text[max(0, s - 60) : min(len(text), e + 60)]
    c_s, _c_e, c_text = clause
    segments = _split_sub_segments(c_text, c_s)
    _seg_s, _seg_e, seg_text = _find_segment_for_entity(segments, s, e)
    return seg_text


def add_assertions(text, entities, llm_generator=None, use_llm=True):
    """HÀM CHÍNH dùng ở Tầng 4. Trả về list entity MỚI (không sửa in-place)
    - entity thuộc ASSERTION_TYPES có thêm field "assertions" (list tên cờ
    đang bật, [] nếu không có cờ nào); entity loại khác giữ nguyên.

    llm_generator: tuple (generator, tokenizer) trả về từ
    layer4_llm_assertions._load_llm() (model hiện dùng: Qwen3.5-9B, xem
    docstring layer4_llm_assertions.py). llm_generator=None -> CHỈ dùng rule
    (bỏ qua Tầng 4b hoàn toàn) - dùng khi muốn đo/nộp thử bản rule-only
    trước khi có Tầng 4b, đúng tinh thần "đo từng phần trước khi gộp" đã áp
    dụng xuyên suốt dự án."""
    rule_results = detect_assertions_rule(text, entities)
    clauses = split_clauses(text)

    final = [dict(ent) for ent in entities]
    uncertain_llm_items = []  # (idx_trong_final, id_trong_batch, text, type, context)
    next_id = 1

    for idx, (ent, r) in enumerate(zip(entities, rule_results)):
        if r is None:
            continue
        final[idx]["assertions"] = assertions_dict_to_list(r)
        if not r["confident"]:
            ctx = _get_context_segment(text, clauses, ent)
            uncertain_llm_items.append((idx, next_id, ent["text"], ent["type"], ctx))
            next_id += 1

    n_uncertain = len(uncertain_llm_items)
    n_llm_fixed = 0

    if use_llm and llm_generator is not None and uncertain_llm_items:
        llm_input = [(bid, txt, typ, ctx) for (_idx, bid, txt, typ, ctx) in uncertain_llm_items]
        llm_results = confirm_assertions_llm(llm_input, llm_generator)
        for (idx, bid, _txt, _typ, _ctx) in uncertain_llm_items:
            if bid in llm_results:
                r = llm_results[bid]
                final[idx]["assertions"] = assertions_dict_to_list(
                    {
                        "isNegated": r["isNegated"],
                        "isFamily": r["isFamily"],
                        "isHistorical": r["isHistorical"],
                    }
                )
                n_llm_fixed += 1

    print(
        f"[layer4] {len(entities)} entity, {n_uncertain} ca rule không chắc "
        f"({n_uncertain}/{max(1, len([r for r in rule_results if r is not None]))} "
        f"entity có assertions), Tầng 4b xác nhận được {n_llm_fixed}/{n_uncertain}."
    )
    return final


if __name__ == "__main__":
    # demo nhanh CHỈ dùng rule (llm_generator=None) - chạy được ngay,
    # không cần GPU/LLM.
    demo_text = (
        "Bệnh nhân không sốt nhưng đau ngực nhiều. Tiền sử gia đình có bố mắc "
        "đái tháo đường type 2. Không ghi nhận sốt, đau đầu nhiều ngày nay."
    )
    demo_entities = [
        {"type": "TRIỆU_CHỨNG", "text": "sốt", "position": [16, 19]},
        {"type": "TRIỆU_CHỨNG", "text": "đau ngực", "position": [26, 34]},
        {"type": "CHẨN_ĐOÁN", "text": "đái tháo đường type 2", "position": [69, 91]},
        {"type": "TRIỆU_CHỨNG", "text": "sốt", "position": [107, 110]},
        {"type": "TRIỆU_CHỨNG", "text": "đau đầu", "position": [112, 119]},
    ]
    result = add_assertions(demo_text, demo_entities, llm_generator=None, use_llm=False)
    for ent in result:
        print(ent)
