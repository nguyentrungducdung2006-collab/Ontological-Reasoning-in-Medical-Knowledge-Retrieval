# Trích xuất thực thể y khoa tiếng Việt (NER + Assertion + Linking)

Pipeline 5 tầng trích xuất thực thể y khoa từ văn bản lâm sàng tiếng Việt tự
do (bệnh án, hỏi đáp bác sĩ–bệnh nhân), gán nhãn ngữ cảnh (phủ định / tiền sử
/ người nhà), và liên kết thực thể sang mã chuẩn quốc tế (RxNorm, ICD‑10).
Xây dựng cho bài toán chấm điểm tự động của BTC, với kỷ luật phát triển xuyên
suốt: **đo trước khi kết luận, không đổi 2 việc cùng lúc**.

## Mục lục

- [Bài toán](#bài-toán)
- [Kiến trúc pipeline](#kiến-trúc-pipeline)
- [Công thức chấm điểm](#công-thức-chấm-điểm)
- [Kết quả](#kết-quả)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Chạy nhanh](#chạy-nhanh)
- [Điểm nhấn kỹ thuật](#điểm-nhấn-kỹ-thuật)
- [Giới hạn hiện tại & hướng phát triển](#giới-hạn-hiện-tại--hướng-phát-triển)

## Bài toán

Đầu vào: 1 file `.txt` chứa văn bản y khoa tiếng Việt tự do (không cấu trúc
cố định — có thể là tóm tắt bệnh án, hỏi đáp trên diễn đàn y tế, ghi chú lâm
sàng dịch từ tiếng Anh...).

Đầu ra: danh sách thực thể, mỗi thực thể gồm `text`, `type`, `position`
(offset ký tự **chính xác tuyệt đối** trên văn bản gốc), và tuỳ loại còn có
thêm `assertions` và/hoặc `candidates`.

| Loại thực thể | `assertions` | `candidates` |
|---|:---:|:---:|
| `TRIỆU_CHỨNG` | ✅ | — |
| `CHẨN_ĐOÁN` | ✅ | ✅ (ICD‑10 VN) |
| `THUỐC` | ✅ | ✅ (RxNorm) |
| `TÊN_XÉT_NGHIỆM` | — | — |
| `KẾT_QUẢ_XÉT_NGHIỆM` | — | — |

`assertions` là tập con của 3 cờ: `isNegated` (bị phủ định), `isFamily`
(thuộc về người nhà, không phải bệnh nhân), `isHistorical` (thuộc tiền sử,
không phải tình trạng hiện tại).

Ví dụ 1 thực thể hoàn chỉnh:

```json
{
  "text": "tăng huyết áp",
  "type": "CHẨN_ĐOÁN",
  "position": [120, 133],
  "assertions": ["isHistorical"],
  "candidates": ["I10"]
}
```

## Kiến trúc pipeline

```
văn bản gốc (*.txt)
        │
        ▼
Tầng 1 · Tiền xử lý          (thư viện dùng chung: tách mệnh đề)
        │
        ▼
Tầng 2 · PhoBERT NER          finetune → export (overlap-chunk) → postprocess
        │
        ▼
Tầng 3 · LLM bổ sung recall    (thử nghiệm, chưa bật trong bài nộp chính thức)
        │
        ▼
Tầng 4 · Assertions            rule-based (4a) + LLM xác nhận ca mơ hồ (4b)
        │
        ▼
Tầng 5 · Candidates            THUỐC → RxNorm  |  CHẨN_ĐOÁN → ICD-10 (VN)
        │
        ▼
Tầng 6 · Validate & đóng gói   khử trùng lặp, kiểm schema, xuất bài nộp
```

Chi tiết vai trò từng file, input/output từng bước, và lệnh chạy tuần tự đầy
đủ: xem [`PIPELINE.md`](./PIPELINE.md).

### Vì sao chọn PhoBERT + overlap-chunk?

Văn bản y khoa thường dài hơn giới hạn 512 token của PhoBERT. Giải pháp: chia
văn bản thành các cửa sổ chồng lấn (`window=400`, `stride=300` ký tự), suy
luận trên từng cửa sổ, rồi chỉ giữ lại dự đoán trong "vùng lõi" (core zone)
của mỗi cửa sổ để tránh cụt thực thể ở ranh giới. Vùng lõi được tính bằng
điểm giữa của phần chồng lấn thật giữa 2 cửa sổ liền kề — đảm bảo phủ kín
100% văn bản, không trùng lặp, không bỏ sót, bất kể cửa sổ bị cắt ngắn bao
nhiêu do quy tắc cắt tại ranh giới từ/dòng.

### Vì sao candidates dùng cả fuzzy + embedding + LLM?

- **Fuzzy match** (rapidfuzz) nhanh, không cần GPU, xử lý tốt đa số ca viết
  đúng chính tả gần giống mô tả chuẩn.
- **Embedding fallback** (sentence-transformers đa ngôn ngữ) bắt được các ca
  chẩn đoán diễn giải khác cách viết chuẩn (từ đồng nghĩa, cách nói khẩu ngữ).
- **LLM chọn lọc cuối** dùng hiểu biết lâm sàng để loại các ứng viên fuzzy/
  embedding "trùng chữ nhưng sai nghĩa", đồng thời có thể chấp nhận 1 mã đúng
  nằm ngoài phạm vi truy hồi hẹp nếu mã đó **có thật** trong toàn bộ bảng mã.
  Mọi câu trả lời của LLM đều đi qua lưới an toàn xác thực lại — không có
  đường nào để mã bịa (không tồn tại) lọt ra output cuối.

## Công thức chấm điểm

```
final_score = 0.3 · text_score + 0.3 · assertions_score + 0.4 · candidates_score
```

- `text_score` = trung bình `(1 − WER)` giữa văn bản khôi phục từ thực thể dự
  đoán và ground truth.
- `assertions_score` = trung bình Jaccard giữa tập cờ dự đoán và ground truth
  trên mọi thực thể `TRIỆU_CHỨNG`/`CHẨN_ĐOÁN`/`THUỐC`.
- `candidates_score` = Jaccard có trọng số theo độ dài trên mọi thực thể
  `CHẨN_ĐOÁN`/`THUỐC`.

Với mỗi thực thể, Jaccard `J(i)`:

| Ground truth | Dự đoán | `J(i)` |
|---|---|:---:|
| Rỗng | Rỗng | `1` |
| Rỗng | Không rỗng | `0` |
| Khác | Khác | `\|gt ∩ pred\| / \|gt ∪ pred\|` |

**Lưu ý quan trọng đã ảnh hưởng nhiều quyết định thiết kế:** 1 thực thể bị
gán **sai loại** so với ground truth bị tính **0 điểm 2 lần** (1 lần dự đoán
thừa ở loại sai, 1 lần bỏ sót ở loại đúng) và mất điểm ở **cả 3 metric cùng
lúc** — đây là lý do Tầng 6 tồn tại như 1 lưới an toàn cuối trước khi nộp.

## Kết quả

Đo trên bài nộp thật (100 file), sau các vòng cải tiến:

| Lần nộp | Điểm tổng | WER | J_assertions | J_candidates |
|---|---:|---:|---:|---:|
| Trước khi bật LLM rerank ICD-10 | — | — | 41.42 | 19.66 |
| Sau khi bật LLM rerank + sửa lỗi tái sử dụng schema | **32.89** | 62.84 | 42.04 | 22.81 |

Đo cục bộ (15 file hold-out tự gán nhãn, dùng để lặp nhanh không tốn lượt nộp
bài thật): `candidates_score` (CHẨN_ĐOÁN) cải thiện từ 0.18 → 0.58 qua các
vòng sửa lỗi retrieval + giảm hành vi "rào trước chọn nhiều mã" của LLM.

## Cấu trúc thư mục

```
pipeline/     # code chạy thật, theo đúng thứ tự Tầng 1 → 5
eval/         # script đo điểm/chẩn đoán lỗi trên dữ liệu hold-out (KHÔNG chạy khi nộp bài)
submission/   # layer6_validate_submission.py - validate & đóng gói bài nộp
PIPELINE.md   # tài liệu chi tiết từng file, input/output, lệnh chạy
README.md     # tài liệu này
```

Danh sách đầy đủ từng file và vai trò: xem [`PIPELINE.md`](./PIPELINE.md).

## Cài đặt

```bash
pip install torch transformers accelerate bitsandbytes outlines \
            rapidfuzz sentence-transformers pyvi requests
```

- **GPU** cần thiết cho: train/suy luận PhoBERT (Tầng 2), LLM xác nhận
  assertions (Tầng 4b, tuỳ chọn), LLM chọn lọc ICD-10 (Tầng 5b, tuỳ chọn).
  Model LLM mặc định: Qwen3.5-9B (~16–18GB VRAM ở bf16, hoặc bật `LOAD_IN_4BIT`
  cho GPU nhỏ hơn kiểu Colab T4).
- Không có GPU: vẫn chạy được Tầng 2 (suy luận CPU, chậm hơn), Tầng 4a
  (rule-only), Tầng 5 với `USE_ICD10_LLM=False` (chỉ fuzzy/embedding).

## Chạy nhanh

```bash
# Tầng 2 - nhận diện thực thể (cần model đã train sẵn)
python3 pipeline/layer2_export_phobert.py
python3 pipeline/layer2_postprocess.py

# Tầng 4 - gán cờ assertions
python3 pipeline/layer4_run.py

# Tầng 5 - liên kết RxNorm / ICD-10
python3 pipeline/layer5_run.py

# Validate & đóng gói trước khi nộp
python3 -c "
import submission.layer6_validate_submission as v6
v6.validate_directory('model1_input', 'model1_output_final_full', 'submission_clean')
"
```

Mỗi script đọc đường dẫn input/output từ hằng số khai báo ở đầu file (sửa
trước khi chạy) — xem chi tiết ở [`PIPELINE.md`](./PIPELINE.md).

## Điểm nhấn kỹ thuật

Một vài quyết định/lỗi thật đã được đo đạc và sửa trong quá trình phát triển
— giữ lại ở đây vì phản ánh đúng phương pháp làm việc của dự án (đo trước khi
kết luận, không suy đoán):

- **Lỗi chồng lấn ranh giới chunk**: cách tính "vùng lõi" cũ giả định mọi
  cửa sổ cách đều nhau — sai khi cửa sổ cuối cùng (thêm riêng để phủ hết văn
  bản) rơi gần cửa sổ áp chót hơn bình thường, gây thực thể trùng lặp thật ở
  31/100 file. Sửa bằng cách tính ranh giới là điểm giữa vùng chồng lấn thật
  giữa 2 cửa sổ, đảm bảo không gap/không overlap trong mọi trường hợp.
- **Lỗi tái sử dụng generator sai schema**: dùng nhầm generator đã gắn cứng
  schema của Tầng 4b cho việc chọn mã ICD-10 ở Tầng 5b — outlines vẫn ép ra
  JSON đúng cú pháp nhưng sai cấu trúc, khiến 100% ca chọn mã bị coi là "LLM
  từ chối" một cách hoàn toàn im lặng, không có dòng lỗi nào. Sửa bằng cách
  tách riêng model thô (không gắn schema) và tự gắn schema đúng cho từng tác
  vụ.
- **Lỗi cổng chặn retrieval**: chỉ chạy embedding fallback khi fuzzy "không
  tự tin" — nhưng đã đo được điểm fuzzy không phản ánh đúng/sai (câu sai vẫn
  ra điểm cao ngang câu đúng), khiến embedding gần như không bao giờ được
  chạy. Sửa bằng cách luôn chạy cả 2 nguồn, để LLM ở bước sau lọc lại.
- **Hành vi "rào trước" của LLM**: sau khi mở rộng candidate pool, LLM có xu
  hướng chọn 2–3 mã anh em cùng họ thay vì chốt đúng 1 mã — làm giảm điểm dù
  retrieval đã cải thiện. Sửa bằng giới hạn số mã tối đa + viết lại prompt
  nhấn mạnh rõ hành vi cần tránh.

## Giới hạn hiện tại & hướng phát triển

- Tầng 3 (LLM bổ sung recall) mới ở mức thử nghiệm, chưa có bằng chứng cải
  thiện đủ ổn định để bật trong bài nộp chính thức.
- Recall của Tầng 2 cho các `CHẨN_ĐOÁN` xuất hiện dưới dạng liệt kê gạch đầu
  dòng (vd danh sách bệnh mãn tính) còn thấp — đây hiện là điểm nghẽn lớn
  nhất cho `assertions_score`, lớn hơn nhiều so với dư địa còn lại ở rule
  Tầng 4.
- `MIN_CONFIDENT_SCORE` ở Tầng 5 là ngưỡng khởi tạo thận trọng, chưa được
  hiệu chỉnh bằng dữ liệu ground truth cục bộ đầy đủ.
