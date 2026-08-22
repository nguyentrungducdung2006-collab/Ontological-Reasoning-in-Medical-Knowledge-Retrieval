# -*- coding: utf-8 -*-
"""
TẦNG 4b - LLM XÁC NHẬN/BỔ SUNG assertions cho các ca Tầng 4a (rule-based)
KHÔNG chắc (confident=False).

BÀI HỌC ĐÃ RÚT RA (từ chính người dùng, bắt buộc phải tuân theo ở file
này): thử LLM cho assertions trước đây THẤT BẠI gần như toàn bộ khi chạy
thật trên văn bản dài, dù model tự nó ĐÚNG khi test riêng lẻ - nguyên nhân
là KỸ THUẬT (JSON bị cắt cụt do max_new_tokens không đủ khi nhồi cả batch
lớn vào 1 lần gọi), KHÔNG PHẢI model kém. Do đó file này BẮT BUỘC:
  1. Batch NHỎ - tối đa BATCH_SIZE (mặc định 5) entity/lần gọi, không hơn.
  2. Constrained decoding - ép output đúng JSON schema cứng bằng thư viện
     `outlines` (KHÔNG để LLM tự do sinh text rồi mới parse - cách cũ chính
     là nguồn gốc lỗi cắt cụt/lệch định dạng).
  3. Retry khi kết quả parse được (đúng schema) nhưng SAI VỀ NGỮ NGHĨA (vd
     số lượng phần tử trả về không khớp batch, id lạ không có trong batch)
     - schema cứng chỉ đảm bảo ĐÚNG CẤU TRÚC, không đảm bảo LLM không bỏ
     sót/thêm thừa phần tử.

CẬP NHẬT MODEL (sau khi Qwen2.5-7B-Instruct cho kết quả phán đoán/gán nhãn
sai nhiều): đổi sang Qwen3.5-9B - cùng cỡ tham số (drop-in, không đổi
VRAM/thời gian chạy), tuân theo instruction + JSON có cấu trúc tốt hơn hẳn
Qwen2.5. Qwen3.5 mặc định TẮT "thinking mode" (không tự sinh <think>...</think>
trước câu trả lời), nhưng vì generator ở đây nhận thẳng 1 chuỗi prompt (không
tự động áp dụng chat template), ta PHẢI tự format prompt qua
tokenizer.apply_chat_template(..., enable_thinking=False) trước khi đưa vào
outlines - xem _build_batch_prompt()/_load_llm() bên dưới. Nếu bỏ qua bước
này, model có thể không hiểu đúng định dạng chat (được train để trả lời theo
turn, không phải completion thô), hoặc tự bật suy luận dài ngốn hết
MAX_NEW_TOKENS_PER_BATCH và tái phát đúng lỗi cắt cụt JSON ban đầu.
Cần transformers>=4.51.0.

SỬA LỖI THẬT ĐÃ GẶP TRÊN COLAB (2 lỗi, đã fix trong _load_llm()/
confirm_assertions_batch() bên dưới):
  1. `TypeError: 'module' object is not callable` tại
     `outlines.models.transformers(...)` - do outlines đã lên v1, API cũ
     (`outlines.models.transformers(model_name, model_kwargs=...)` +
     `outlines.generate.json(model, Schema)`) KHÔNG còn tồn tại. API mới
     (v1): tự load model+tokenizer bằng transformers như bình thường, rồi
     `outlines.from_transformers(hf_model, hf_tokenizer)` để bọc thành
     Outlines model, và `outlines.Generator(model, Schema)` để tạo
     generator. Generator giờ LUÔN trả về 1 chuỗi JSON thô (không tự parse
     thành object Pydantic như bản cũ) - phải tự gọi
     `Schema.model_validate_json(raw)`.
  2. Tham số số token sinh ra PHẢI là `max_new_tokens` (bản cũ dùng nhầm
     `max_tokens` - outlines v1 mặc định max_new_tokens=20 nếu không nhận
     đúng tên tham số, cực kỳ dễ gây JSON bị cắt cụt/rỗng - nhiều khả năng
     đây là 1 nguyên nhân góp phần vào lỗi gán nhãn bạn gặp với
     Qwen2.5-7B-Instruct, không hẳn chỉ do chất lượng model).

Cài đặt: pip install "outlines>=1.0" "transformers>=4.51.0" accelerate bitsandbytes
"""

import json

from pydantic import BaseModel

# Sửa hằng số này trước khi chạy trên Colab
LLM_MODEL_NAME = "Qwen/Qwen3.5-9B"
LOAD_IN_4BIT = True
BATCH_SIZE = 5  # BẮT BUỘC nhỏ - xem lý do ở docstring đầu file
MAX_RETRIES = 3
MAX_NEW_TOKENS_PER_BATCH = 400  # 5 entity x ~80 token/entity - vẫn nhỏ, an toàn


class AssertionItem(BaseModel):
    id: int
    isNegated: bool
    isFamily: bool
    isHistorical: bool


class AssertionBatchResult(BaseModel):
    results: list[AssertionItem]


_PROMPT_TEMPLATE = """Với TỪNG khái niệm y tế dưới đây, xác định 3 cờ boolean CHỈ dựa vào đúng ngữ cảnh cho sẵn của khái niệm đó (không suy diễn ngoài ngữ cảnh, không dùng ngữ cảnh của khái niệm khác):
- isNegated: khái niệm này có bị PHỦ ĐỊNH trong ngữ cảnh (không xảy ra/không có/đã loại trừ) không?
- isFamily: khái niệm này thuộc về NGƯỜI THÂN của bệnh nhân (không phải chính bệnh nhân) không?
- isHistorical: khái niệm này thuộc TIỀN SỬ (đã xảy ra trong quá khứ, không phải tình trạng hiện tại) không?

DANH SÁCH (trả lời cho ĐỦ và ĐÚNG số thứ tự id sau, không thêm/bớt):
{items_block}

Trả lời bằng JSON đúng schema đã cho, "id" phải khớp đúng số thứ tự ở trên.
"""


def _load_base_model():
    """Load model+tokenizer HF THÔ (outlines-wrapped, CHƯA gắn schema cụ
    thể nào) - CHỈ load 1 LẦN weight thật, dùng chung cho MỌI schema cần
    constrained decoding (assertions ở Tầng 4b, chọn mã ICD-10 ở Tầng 5b...).

    LỖI THẬT ĐÃ GẶP (đo trên 15 file holdout Tầng 5): _load_llm() cũ trả
    thẳng 1 generator ĐÃ GẮN CỨNG schema AssertionBatchResult - khi Tầng 5
    tái sử dụng generator đó cho việc chọn mã ICD-10 (prompt hoàn toàn khác),
    outlines vẫn ép output đúng khuôn AssertionBatchResult
    ({"results":[{"id","isNegated","isFamily","isHistorical"}]}) BẤT KỂ nội
    dung prompt - ra JSON hợp lệ về cú pháp nhưng SAI HOÀN TOÀN về nội dung
    (không có key "codes"), khiến add_icd10_candidates() luôn nhận về rỗng
    một cách ẢO (không phải do LLM đánh giá "không mã nào khớp" thật). Từ
    giờ: schema PHẢI được gắn RIÊNG cho từng tác vụ qua outlines.Generator(
    model, Schema) - dùng CHUNG `model` (không tốn thêm VRAM vì Generator
    chỉ là 1 lớp bọc nhẹ + logits processor, không nhân bản trọng số model).

    Trả về (model, tokenizer) - model đã outlines.from_transformers(...),
    dùng để tạo bao nhiêu Generator/schema tuỳ ý mà không cần load lại."""
    import outlines
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_kwargs = {}
    if LOAD_IN_4BIT:
        import torch
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
    hf_model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_NAME, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    model = outlines.from_transformers(hf_model, tokenizer)
    return model, tokenizer


def _load_llm():
    """Giữ nguyên hành vi CŨ (tương thích ngược cho layer4_run.py và mọi
    nơi khác đang gọi _load_llm() mong đợi generator gắn sẵn schema
    assertions) - giờ chỉ là 1 lớp mỏng gọi _load_base_model() rồi gắn
    schema AssertionBatchResult. Nơi khác (vd Tầng 5) cần schema KHÁC PHẢI
    tự gọi _load_base_model() rồi tự tạo outlines.Generator(model, SchemaRiêng)
    - KHÔNG được tái sử dụng generator trả về từ hàm này cho tác vụ khác."""
    import outlines

    model, tokenizer = _load_base_model()
    generator = outlines.Generator(model, AssertionBatchResult)
    return generator, tokenizer


def _build_batch_prompt(batch_items, tokenizer):
    """batch_items: list (id:int, entity_text:str, entity_type:str,
    context_text:str) - context_text nên là đoạn NGẮN (đoạn con/clause từ
    Tầng 4a), KHÔNG cần đưa cả văn bản gốc vào đây.

    Format qua tokenizer.apply_chat_template(enable_thinking=False) để: (1)
    model instruct nhận đúng định dạng đã được train (turn user/assistant,
    không phải completion thô), (2) đảm bảo KHÔNG bật thinking mode dù model
    có mặc định thế nào - tránh model tự sinh <think>...</think> dài ngốn
    hết MAX_NEW_TOKENS_PER_BATCH, tái phát đúng lỗi cắt cụt JSON đã fix."""
    lines = []
    for (item_id, entity_text, entity_type, context_text) in batch_items:
        lines.append(
            f'{item_id}. Khái niệm: "{entity_text}" ({entity_type}). '
            f'Ngữ cảnh: "{context_text}"'
        )
    content = _PROMPT_TEMPLATE.format(items_block="\n".join(lines))
    if tokenizer is None:
        # chỉ dùng khi test logic với generator giả lập (xem khối __main__)
        # - không có tokenizer thật thì không cần chat template.
        return content
    messages = [{"role": "user", "content": content}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def chunk_batches(items, size=BATCH_SIZE):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _validate_semantic(batch_items, parsed_result):
    """Kiểm tra kết quả ĐÃ ĐÚNG SCHEMA (outlines đảm bảo) nhưng có thể vẫn
    SAI NGỮ NGHĨA (thiếu/thừa id, id lạ). Trả về dict {id: AssertionItem}
    nếu hợp lệ, None nếu không hợp lệ (cần retry)."""
    expected_ids = {item[0] for item in batch_items}
    got_ids = {r.id for r in parsed_result.results}
    if expected_ids != got_ids:
        return None
    return {r.id: r for r in parsed_result.results}


def confirm_assertions_batch(batch_items, generator_and_tokenizer):
    """Gọi LLM cho ĐÚNG 1 batch (đã <= BATCH_SIZE), có retry khi sai ngữ
    nghĩa. Trả về dict {id: {"isNegated","isFamily","isHistorical"}} - id
    nào không lấy được kết quả hợp lệ sau MAX_RETRIES lần thì KHÔNG có mặt
    trong dict trả về (caller tự quyết định fallback, vd giữ nguyên kết quả
    rule-based cũ thay vì đoán bừa).

    generator_and_tokenizer: tuple (generator, tokenizer) như _load_llm()
    trả về. Nếu tokenizer=None (vd generator giả lập trong khối test bên
    dưới, không cần chat template thật), dùng thẳng nội dung prompt thô.

    LƯU Ý (outlines v1): generator(...) trả về CHUỖI JSON THÔ (không tự
    parse thành object như bản outlines 0.x cũ) - phải tự
    AssertionBatchResult.model_validate_json(raw). Tham số số token PHẢI là
    max_new_tokens (không phải max_tokens - tên sai sẽ khiến outlines dùng
    default max_new_tokens=20, cực dễ cắt cụt JSON)."""
    generator, tokenizer = generator_and_tokenizer
    prompt = _build_batch_prompt(batch_items, tokenizer)
    for attempt in range(MAX_RETRIES):
        try:
            raw = generator(prompt, max_new_tokens=MAX_NEW_TOKENS_PER_BATCH)
            parsed = AssertionBatchResult.model_validate_json(raw)
        except Exception:
            continue  # lỗi sinh/generation/parse - thử lại (KHÔNG đoán bừa)
        valid = _validate_semantic(batch_items, parsed)
        if valid is not None:
            return {
                item_id: {
                    "isNegated": r.isNegated,
                    "isFamily": r.isFamily,
                    "isHistorical": r.isHistorical,
                }
                for item_id, r in valid.items()
            }
    return {}  # hết lượt retry vẫn không hợp lệ - trả rỗng, caller tự fallback


def confirm_assertions_llm(items, generator_and_tokenizer):
    """HÀM CHÍNH. items: list (id, entity_text, entity_type, context_text).
    generator_and_tokenizer: tuple (generator, tokenizer) từ _load_llm().
    Trả về dict {id: {"isNegated","isFamily","isHistorical"}} gộp từ TẤT
    CẢ batch (mỗi batch <= BATCH_SIZE, gọi generator riêng cho từng batch -
    ĐÚNG yêu cầu bắt buộc "batch nhỏ", không gộp hết vào 1 lần gọi)."""
    merged = {}
    for batch in chunk_batches(items, BATCH_SIZE):
        merged.update(confirm_assertions_batch(batch, generator_and_tokenizer))
    return merged


if __name__ == "__main__":
    # demo/test phần KHÔNG cần LLM thật: chunking + validate ngữ nghĩa +
    # retry, dùng generator GIẢ LẬP để test logic mà không cần GPU/outlines.
    # Generator giả trả về CHUỖI JSON THÔ (giống đúng interface outlines v1
    # thật - xem confirm_assertions_batch()), KHÔNG trả object đã parse sẵn,
    # để test luôn phủ được cả bước AssertionBatchResult.model_validate_json.
    call_count = {"n": 0}

    def _fake_generator_good(prompt, max_new_tokens=None):
        # trả lời ĐÚNG ngay lần đầu cho mọi id có trong prompt
        ids = [int(line.split(".", 1)[0]) for line in prompt.splitlines() if line[:1].isdigit()]
        results = [
            {"id": i, "isNegated": i % 2 == 0, "isFamily": False, "isHistorical": False}
            for i in ids
        ]
        return json.dumps({"results": results}, ensure_ascii=False)

    def _fake_generator_flaky(prompt, max_new_tokens=None):
        # lần đầu trả THIẾU 1 id (giả lập lỗi ngữ nghĩa) -> phải retry mới đúng
        call_count["n"] += 1
        ids = [int(line.split(".", 1)[0]) for line in prompt.splitlines() if line[:1].isdigit()]
        if call_count["n"] == 1:
            ids = ids[:-1]  # thiếu 1 id
        results = [
            {"id": i, "isNegated": False, "isFamily": True, "isHistorical": False}
            for i in ids
        ]
        return json.dumps({"results": results}, ensure_ascii=False)

    items = [
        (1, "sốt", "TRIỆU_CHỨNG", "Bệnh nhân không sốt."),
        (2, "ho", "TRIỆU_CHỨNG", "Bệnh nhân ho nhiều."),
        (3, "đau đầu", "TRIỆU_CHỨNG", "Không ghi nhận sốt, đau đầu nhiều ngày nay."),
        (4, "tăng huyết áp", "CHẨN_ĐOÁN", "Bố bệnh nhân có tăng huyết áp."),
        (5, "đái tháo đường", "CHẨN_ĐOÁN", "Tiền sử đái tháo đường 5 năm."),
        (6, "viêm phổi", "CHẨN_ĐOÁN", "Chẩn đoán viêm phổi."),
    ]

    print("--- test chunk_batches (BATCH_SIZE=5) ---")
    batches = list(chunk_batches(items, 5))
    print("Số batch:", len(batches), "- kích thước từng batch:", [len(b) for b in batches])
    assert len(batches) == 2 and len(batches[0]) == 5 and len(batches[1]) == 1

    print("\n--- test generator luôn đúng ngay lần đầu ---")
    result = confirm_assertions_llm(items, (_fake_generator_good, None))
    print(result)
    assert set(result.keys()) == {1, 2, 3, 4, 5, 6}

    print("\n--- test generator lỗi lần đầu (thiếu id) -> phải retry mới đủ ---")
    call_count["n"] = 0
    result2 = confirm_assertions_llm(items[:5], (_fake_generator_flaky, None))
    print("Số lần gọi generator cho batch này:", call_count["n"])
    print(result2)
    assert set(result2.keys()) == {1, 2, 3, 4, 5}
    assert call_count["n"] == 2  # lần 1 thiếu id -> phải gọi lại lần 2 mới đủ

    print("\nOK - toàn bộ test logic (không cần LLM thật) đều đúng.")
