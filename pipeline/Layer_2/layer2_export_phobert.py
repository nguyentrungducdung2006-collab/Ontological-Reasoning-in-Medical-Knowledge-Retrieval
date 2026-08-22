# -*- coding: utf-8 -*-
"""
TẦNG 2b - Infer PhoBERT (overlap-chunk) trên 100 file input BTC.

Dùng lại đúng kỹ thuật overlap-chunk (window=400/stride=300) đã kiểm chứng
hiệu quả ở bản vihealthbert trước đây (giảm lỗi cụt entity ở ranh giới
chunk từ 5.7% xuống ~0.1% trên dữ liệu thật) - không đổi 2 việc (tokenizer
+ windowing) cùng lúc để còn biết chính xác thay đổi nào gây ra khác biệt.

KHÔNG bỏ qua file đã tồn tại trong OUTPUT_DIR (khác với 1 script cũ từng
có bug: "if os.path.exists(out_path): continue" khiến chạy lại vô tình dùng
lại kết quả cũ/stale mà không hay biết - bài học đã trả giá thật trong dự
án). Script này LUÔN ghi đè, đảm bảo output luôn phản ánh đúng model/lần
chạy hiện tại.

Chạy: python3 layer2_export_phobert.py
"""

import json
import os

import torch
from transformers import AutoTokenizer

from layer2_tokenizer_utils import word_tokenize_with_offsets
from layer2_finetune_phobert import (
    ASCII_LABEL,
    ID2LABEL,
    MAX_LENGTH,
    PhoBertForTokenClassification,
    to_phobert_form,
)

# Sửa các đường dẫn này trước khi chạy trên Colab
MODEL_DIR = "/content/drive/MyDrive/btc_backup/phobert-ner-finetuned"
INPUT_DIR = "/content/drive/MyDrive/btc_backup/model1_input"
OUTPUT_DIR = "/content/drive/MyDrive/btc_backup/model1_output_phobert"

WINDOW = 400
STRIDE = 300
EDGE_MARGIN = (WINDOW - STRIDE) // 2

ASCII2LABEL = {v: k for k, v in ASCII_LABEL.items()}
LABEL_EXTRA_FIELDS = {
    "TRIỆU_CHỨNG": ["assertions"],
    "CHẨN_ĐOÁN": ["candidates", "assertions"],
    "THUỐC": ["candidates", "assertions"],
    "TÊN_XÉT_NGHIỆM": [],
    "KẾT_QUẢ_XÉT_NGHIỆM": [],
}


def chunk_document_overlap(text, window=WINDOW, stride=STRIDE):
    n = len(text)
    if n == 0:
        return []
    raw_starts = list(range(0, max(n - window, 0) + 1, stride))
    if not raw_starts or raw_starts[-1] + window < n:
        raw_starts.append(max(n - window, 0))
    seen, starts = set(), []
    for s in raw_starts:
        if s not in seen:
            seen.add(s)
            starts.append(s)
    chunks = []
    for i, start in enumerate(starts):
        end = min(start + window, n)
        if end < n:
            back = text.rfind(" ", start, end)
            nl_back = text.rfind("\n", start, end)
            cut = max(back, nl_back)
            if cut > start:
                end = cut + 1
        chunks.append((start, text[start:end], i == 0, i == len(starts) - 1))
    return chunks


def core_zone(chunk_len, is_first, is_last, window=WINDOW, margin=EDGE_MARGIN):
    """GIỮ LẠI hàm này (không xoá) để không phá vỡ chỗ khác có thể đang
    import nó, nhưng KHÔNG còn dùng trong predict_document() nữa - xem
    assign_core_zones() bên dưới và lý do trong docstring của nó."""
    lo = 0 if is_first else margin
    hi = chunk_len if is_last else min(chunk_len, window - margin)
    return lo, hi


def assign_core_zones(chunks, margin=EDGE_MARGIN):
    """Tính vùng LÕI (core zone) TUYỆT ĐỐI cho từng chunk - chunk liền kề
    chia nhau CHÍNH XÁC đúng vùng văn bản mà CẢ HAI cùng có, không chunk
    nào tính margin ĐỘC LẬP dựa trên vị trí bắt đầu của chính nó (cách cũ
    ở core_zone() phía trên).

    LỖI THẬT #1 ĐÃ GẶP (31/100 file input BTC dính - đo bằng layer6_
    validate_submission.py, phát hiện hàng loạt entity bị dự đoán TRÙNG
    LẶP): cách tính margin độc lập cũ giả định MỌI chunk cách nhau ĐÚNG
    stride=300 ký tự - đúng cho các chunk thường (start = k*stride), nhưng
    chunk CUỐI CÙNG (thêm riêng bằng công thức max(n-window,0) để đảm bảo
    phủ hết văn bản dù n không chia hết cho stride) có thể rơi RẤT GẦN
    chunk áp chót. Ví dụ thật (file 12.txt, n=2844): chunk áp chót bắt đầu
    ở 2400, chunk cuối bắt đầu ở 2444 - chỉ cách 44 ký tự thay vì 300 -
    khiến 2 vùng lõi tính ĐỘC LẬP theo margin cố định chồng lấn tới 256 ký
    tự, mọi entity trong vùng chồng lấn bị dự đoán 2 LẦN.

    LỖI THẬT #2 ĐÃ GẶP (bản sửa lần 1 - dùng con trỏ "covered_until" tuần
    tự với hi = chunk_end - margin): hi tính theo ĐỘ DÀI THỰC TẾ của chunk
    (chunk_len, vốn hay bị cắt ngắn hơn window=400 do cắt tại ranh giới
    từ/dòng), trong khi lo của chunk kế tiếp tính theo start (bắt đầu RAW,
    cách đều đúng stride=300). Khi 1 chunk bị cắt ngắn NHIỀU (chunk_len <
    window - margin = 350, tức bị cắt hơn 50 ký tự so với 400 - hoàn toàn
    có thể xảy ra với đoạn text ít khoảng trắng), hi = start + chunk_len -
    margin < start + 300 = lo của chunk kế tiếp -> xuất hiện KHOẢNG TRỐNG
    thật giữa 2 vùng lõi mà KHÔNG chunk nào cover - đây rất có thể là
    nguyên nhân khiến 1 lần đo thật cho WER XẤU ĐI sau khi tưởng đã sửa
    xong lỗi trùng lặp (entity rơi đúng khoảng trống bị bỏ sót hoàn toàn).
    File 12.txt dùng để test lần đầu tình cờ mọi chunk đều bị cắt rất ít
    (<=3 ký tự) nên không lộ ra lỗi này.

    SỬA (lần 2, tổng quát, không phụ thuộc chunk bị cắt bao nhiêu): ranh
    giới giữa mỗi cặp chunk liền kề (i, i+1) = ĐIỂM GIỮA của vùng chồng lấn
    THẬT SỰ giữa 2 chunk đó, tức [start(i+1), end(i)] (end(i) = start(i) +
    độ dài THỰC TẾ sau khi cắt). Vì điểm giữa này luôn nằm trong khoảng
    [start(i+1), end(i)] theo định nghĩa, nó CHẮC CHẮN nằm trong phạm vi
    văn bản mà CẢ HAI chunk đều thực sự có - nên không bao giờ tạo khoảng
    trống (ranh giới < start(i+1)) lẫn chồng lấn (ranh giới > end(i)), bất
    kể chunk bị cắt ngắn bao nhiêu. Trường hợp cực hiếm 2 chunk không còn
    chồng lấn thật nữa (end(i) < start(i+1) - chunk bị cắt còn dưới
    stride=300 ký tự) thì dùng end(i) làm ranh giới (best-effort, chấp
    nhận khả năng nhỏ có khoảng trống còn hơn không xử lý gì).

    Trả về list [(abs_lo, abs_hi), ...] cùng thứ tự với `chunks` (list trả
    về từ chunk_document_overlap())."""
    n = len(chunks)
    if n == 0:
        return []

    boundaries = [None] * (n + 1)
    boundaries[0] = chunks[0][0]  # đầu văn bản
    for i in range(n - 1):
        start_i, text_i, _, _ = chunks[i]
        start_j, _text_j, _, _ = chunks[i + 1]
        end_i = start_i + len(text_i)
        if start_j <= end_i:
            boundaries[i + 1] = (start_j + end_i) // 2
        else:
            boundaries[i + 1] = end_i  # hiếm - không còn chồng lấn thật
    last_start, last_text, _, _ = chunks[-1]
    boundaries[n] = last_start + len(last_text)  # hết văn bản

    zones = []
    for i in range(n):
        lo, hi = boundaries[i], boundaries[i + 1]
        if hi < lo:
            hi = lo  # phòng hờ thứ tự bất thường - vùng lõi rỗng
        zones.append((lo, hi))
    return zones


def bio_to_spans(token_records):
    spans = []
    current = None
    for start, end, label in token_records:
        if label == "O" or "-" not in label:
            if current:
                spans.append(current)
                current = None
            continue
        prefix, type_code = label.split("-", 1)
        if prefix == "B" or current is None or current[0] != type_code:
            if current:
                spans.append(current)
            current = [type_code, start, end]
        else:
            current[2] = end
    if current:
        spans.append(current)
    return spans


def predict_chunk_labels(chunk_text, model, tokenizer, device):
    """Trả về list (local_start, local_end, label) trong toạ độ CỤC BỘ của
    chunk_text (chưa cộng offset của chunk trong văn bản gốc)."""
    words = word_tokenize_with_offsets(chunk_text)
    if not words:
        return []
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    input_ids = [cls_id] if cls_id is not None else []
    word_records = []  # (local_start, local_end, vị trí subword đầu trong input_ids)
    for (ws, we, wt) in words:
        piece_ids = tokenizer.encode(to_phobert_form(wt), add_special_tokens=False)
        if not piece_ids:
            continue
        if len(input_ids) + len(piece_ids) >= MAX_LENGTH - 1:
            break
        word_records.append((ws, we, len(input_ids)))
        input_ids.extend(piece_ids)
    if sep_id is not None:
        input_ids.append(sep_id)
    if not word_records:
        return []

    input_tensor = torch.tensor([input_ids]).to(device)
    attention_mask = torch.tensor([[1] * len(input_ids)]).to(device)
    word_positions = torch.tensor([[wr[2] for wr in word_records]]).to(device)
    word_mask = torch.ones(1, len(word_records), dtype=torch.bool).to(device)

    with torch.no_grad():
        preds = model(input_tensor, attention_mask, word_positions, word_mask)[0]
    labels = [ID2LABEL.get(p.item(), "O") for p in preds]
    return [(ws, we, label) for (ws, we, _pos), label in zip(word_records, labels)]


def predict_document(text, model, tokenizer, device):
    """LỖI THẬT ĐÃ GẶP (31/100 file input BTC dính, phát hiện qua Tầng 6):
    trước đây dùng core_zone(chunk_len, is_first, is_last) tính margin ĐỘC
    LẬP cho từng chunk dựa trên vị trí bắt đầu của chính nó - SAI khi chunk
    CUỐI CÙNG (thêm riêng để phủ hết văn bản) rơi gần chunk áp chót hơn 1
    stride bình thường, gây chồng lấn vùng lõi -> entity bị dự đoán trùng
    lặp. Giờ dùng assign_core_zones() (track ranh giới TUYỆT ĐỐI tuần tự,
    xem docstring của nó) - đảm bảo không chồng lấn dù chunk cách nhau bất
    thường thế nào."""
    all_token_records = []
    chunks = chunk_document_overlap(text)
    zones = assign_core_zones(chunks)
    for (chunk_start, chunk_text, is_first, is_last), (abs_lo, abs_hi) in zip(chunks, zones):
        if not chunk_text.strip():
            continue
        for (local_start, local_end, label) in predict_chunk_labels(chunk_text, model, tokenizer, device):
            g_start, g_end = chunk_start + local_start, chunk_start + local_end
            if abs_lo <= g_start and g_end <= abs_hi:
                all_token_records.append((g_start, g_end, label))

    all_token_records.sort(key=lambda r: r[0])
    raw_spans = bio_to_spans(all_token_records)
    entities = []
    for type_code, start, end in raw_spans:
        label = ASCII2LABEL.get(type_code)
        if label is None:
            continue
        entity = {"text": text[start:end], "type": label}
        for field in LABEL_EXTRA_FIELDS[label]:
            entity[field] = []
        entity["position"] = [start, end]
        entities.append(entity)
    return entities


def main():
    if not os.path.isdir(INPUT_DIR):
        print(f"LỖI: không tìm thấy '{INPUT_DIR}' - sửa INPUT_DIR ở đầu file.")
        return
    if not os.path.isdir(MODEL_DIR):
        print(f"LỖI: không tìm thấy model '{MODEL_DIR}' - sửa MODEL_DIR, hoặc train "
              f"trước bằng layer2_finetune_phobert.py.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dùng device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = PhoBertForTokenClassification.from_pretrained_dir(MODEL_DIR, len(ID2LABEL))
    model.eval().to(device)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    txt_files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".txt"))
    print(f"Tìm thấy {len(txt_files)} file trong {INPUT_DIR}")

    for fname in txt_files:
        out_path = os.path.join(OUTPUT_DIR, fname.replace(".txt", ".json"))
        with open(os.path.join(INPUT_DIR, fname), "r", encoding="utf-8") as f:
            text = f.read()
        entities = predict_document(text, model, tokenizer, device)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(entities, f, ensure_ascii=False, indent=2)
        print(f"{fname}: {len(entities)} thực thể -> {out_path}")

    print(f"\nXong. Kết quả tại {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
