# Pipeline trích xuất entity y khoa (Tầng 1 → Tầng 5)

Tài liệu này mô tả **luồng chạy thật** để xử lý 1 văn bản y khoa từ đầu vào thô
đến output cuối cùng (entity + assertions + candidates), dùng để cấu trúc lại
repo trên GitHub. Chỉ liệt kê các file **thuộc pipeline chạy thật** — các file
đo điểm/chẩn đoán/kiểm tra nội bộ được liệt kê riêng ở cuối, không nằm trong
luồng chạy chính.

## Sơ đồ luồng dữ liệu

```
model1_input/ (*.txt gốc)
        │
        ▼
┌───────────────────┐
│ Tầng 1 - preprocess │  (thư viện dùng chung, không bắt buộc chạy độc lập)
└───────────────────┘
        │
        ▼
┌───────────────────────────┐
│ Tầng 2 - PhoBERT NER       │
│  a) finetune (train 1 lần) │
│  b) export (inference)     │──▶ model1_output_phobert/
│  c) postprocess             │──▶ model1_output_phobert_clean/
└───────────────────────────┘
        │
        ▼ (tuỳ chọn)
┌───────────────────────────┐
│ Tầng 3 - LLM bổ sung recall │  (thư viện, chưa có runner theo thư mục)
└───────────────────────────┘
        │
        ▼
┌───────────────────────────┐
│ Tầng 4 - Assertions         │
│  a) rule-based              │
│  b) LLM xác nhận (tuỳ chọn) │──▶ model1_output_final_assertions/
└───────────────────────────┘
        │
        ▼
┌───────────────────────────┐
│ Tầng 5 - Candidates         │
│  a) THUỐC → RxNorm          │
│  b) CHẨN_ĐOÁN → ICD-10 (VN) │──▶ model1_output_final_full/  (nộp bài)
└───────────────────────────┘
```

## Chi tiết từng tầng

### Tầng 1 — Tiền xử lý (`layer1_preprocess.py`)

- Vai trò chính: **thư viện dùng chung** — `split_clauses()` được Tầng 4 import
  trực tiếp (tách mệnh đề để xác định phạm vi phủ định/tiền sử/người nhà).
- `main()` của file này chỉ chạy 1 tác vụ **chẩn đoán độc lập, không bắt buộc**
  (quét Unicode NFD/NFC lẫn lộn + đánh dấu cấu trúc văn bản, ghi ra
  `layer1_output.jsonl` để xem thủ công) — không phải input bắt buộc của Tầng 2.
- Không có phụ thuộc vào layer khác.

### Tầng 2 — Nhận diện entity (PhoBERT NER)

Chạy theo đúng thứ tự 3 bước:

1. **`layer2_tokenizer_utils.py`** — thư viện tách từ tiếng Việt cho PhoBERT
   (`word_tokenize_with_offsets`), giữ nguyên vị trí ký tự trên text gốc.
   Được `layer2_export_phobert.py` import.
2. **`layer2_finetune_phobert.py`** — script **train** model (chạy 1 lần để có
   checkpoint, không phải chạy mỗi lần suy luận). Định nghĩa luôn
   `PhoBertForTokenClassification`, `ID2LABEL`, `ASCII_LABEL`, `MAX_LENGTH`,
   `to_phobert_form` — các hằng số/class này được `layer2_export_phobert.py`
   import lại để suy luận, nên file này vẫn cần có trong repo dù không chạy
   lại thường xuyên.
   - Phụ thuộc chuẩn bị dữ liệu train (chạy trước, 1 lần):
     `layer2_split_target100.py` — tách hold-out test set + ép 1 phần validation,
     tránh rò rỉ dữ liệu.
3. **`layer2_export_phobert.py`** — suy luận thật (overlap-chunk window=400/
   stride=300, `assign_core_zones()` chống trùng lặp/khoảng trống ở ranh giới
   chunk). Input: `model1_input/*.txt` → Output: `model1_output_phobert/*.json`.
4. **`layer2_postprocess.py`** — dọn hậu kỳ (lọc thủ thuật điều trị bị nhầm
   loại, mở rộng span liều thuốc/tên ghép ngoặc, cắt tại xuống dòng, nhân bản
   nhãn cho các lần lặp lại giống hệt trong văn bản). Input:
   `model1_output_phobert/` → Output: `model1_output_phobert_clean/`.

### Tầng 3 — LLM bổ sung recall (`layer3_llm_recall.py`)

- **Thư viện, KHÔNG có runner theo thư mục** (không có `INPUT_DIR`/`OUTPUT_DIR`/
  `main()` xử lý hàng loạt) — hiện chỉ được gọi qua script đo điểm nội bộ, và
  **không được bật trong bài nộp chính thức** (LLM còn sinh nhiều lỗi/hallucinate
  theo ghi nhận thực tế). Giữ trong repo như 1 module thử nghiệm, đánh dấu rõ
  trạng thái "experimental / not wired into production run" trong README.
- Nếu muốn đưa vào luồng chạy thật, cần tự viết thêm 1 `layer3_run.py` theo
  đúng khuôn của `layer4_run.py`/`layer5_run.py` trước.

### Tầng 4 — Assertions (isNegated / isFamily / isHistorical)

1. **`layer4_rule_assertions.py`** — Tầng 4a, rule-based (từ khoá phủ định/gia
   đình/tiền sử theo mệnh đề + theo tiêu đề mục liệt kê).
2. **`layer4_llm_assertions.py`** — Tầng 4b, LLM xác nhận cho các ca rule
   không chắc (`_load_base_model()` dùng chung cho cả Tầng 4b lẫn Tầng 5b để
   không tốn thêm VRAM).
3. **`layer4_pipeline.py`** — gộp 4a + 4b (`add_assertions()`).
4. **`layer4_run.py`** — script chạy thật, đọc/ghi file. Input:
   `model1_output_phobert_clean/` (+ text gốc) → Output:
   `model1_output_final_assertions/`. Cờ `USE_LLM` bật/tắt bước 4b.

### Tầng 5 — Candidates (RxNorm / ICD-10)

1. **`layer5_thuoc_rxnorm.py`** — Tầng 5a, tra cứu RxNorm cho entity THUỐC
   (`add_rxnorm_candidates()`), có cache đĩa.
2. **`layer5_chandoan_icd10.py`** — Tầng 5b, tra cứu ICD-10 (VN) cho entity
   CHẨN_ĐOÁN: fuzzy match → embedding fallback → LLM chọn lọc cuối (tất cả đều
   qua lưới an toàn chống bịa mã).
3. **`layer5_run.py`** — script chạy thật, gộp cả 5a + 5b. Input:
   `model1_output_final_assertions/` (+ text gốc) → Output:
   `model1_output_final_full/` (**đây là thư mục dùng để đóng gói nộp bài**).
   Có cờ resume `SKIP_EXISTING_OUTPUT` khi mất GPU/quota giữa chừng.

## Thứ tự chạy tóm tắt

```bash
# 1) (tuỳ chọn) chẩn đoán unicode/cấu trúc văn bản
python3 layer1_preprocess.py

# 2) Tầng 2 - NER
python3 layer2_split_target100.py   # chỉ chạy 1 lần trước khi train
python3 layer2_finetune_phobert.py  # train model (1 lần, tốn GPU)
python3 layer2_export_phobert.py    # suy luận
python3 layer2_postprocess.py       # hậu xử lý

# 3) Tầng 3

# 4) Tầng 4 - assertions
python3 layer4_run.py

# 5) Tầng 5 - candidates (bước cuối, output dùng để nộp bài)
python3 layer5_run.py
```

## Các file KHÔNG thuộc luồng chạy chính (đo điểm / chẩn đoán / kiểm tra nội bộ)

Không đưa vào cấu trúc "pipeline" chính khi tổ chức lại repo — có thể xếp vào
1 thư mục riêng kiểu `eval/` hoặc `tools/` nếu vẫn muốn giữ lại tham khảo:

- `layer2_eval_holdout.py`, `layer2_audit_label_overlaps.py`,
  `layer2_diagnose_errors.py`, `layer2_check_chunk_overlap_bug.py`,
  `layer2_check_zone_tiling.py`
- `layer3_eval_holdout.py`, `layer3_test_llm_call.py`
- `layer4_test_llm_call.py`, `layer4_eval_holdout.py`,
  `layer4_eval_holdout_real.py`, `layer4_diagnose_assertions.py`,
  `layer4_diff_outputs.py`
- `layer5_score_candidates.py`, `layer5_eval_on_holdout.py`,
  `layer5_diagnose_icd10.py`
- `layer6_validate_submission.py` — lưới validate/dedup cuối trước khi đóng
  gói nộp bài thật (không nằm trong khoảng Tầng 1–5 bạn yêu cầu, nhưng nên
  biết là bước cuối THỰC TẾ vẫn có trước khi zip nộp bài — cân nhắc thêm vào
  nếu muốn tài liệu phản ánh đúng quy trình nộp bài đầy đủ).

## Gợi ý cấu trúc thư mục cho GitHub

```
repo/
├── pipeline/
│   ├── layer1_preprocess.py
│   ├── layer2_tokenizer_utils.py
│   ├── layer2_split_target100.py
│   ├── layer2_finetune_phobert.py
│   ├── layer2_export_phobert.py
│   ├── layer2_postprocess.py
│   ├── layer3_llm_recall.py
│   ├── layer4_rule_assertions.py
│   ├── layer4_llm_assertions.py
│   ├── layer4_pipeline.py
│   ├── layer4_run.py
│   ├── layer5_thuoc_rxnorm.py
│   ├── layer5_chandoan_icd10.py
│   └── layer5_run.py
├── eval/
│   └── (toàn bộ file đo điểm/chẩn đoán liệt kê ở trên)
├── submission/
│   └── layer6_validate_submission.py
└── PIPELINE.md
```
