# -*- coding: utf-8 -*-
"""
TẦNG 2a - Train PhoBERT cho bài toán NER khái niệm y tế (joint span+type,
BIO cấp TỪ thay vì cấp âm tiết).

KHÔNG dùng CRF mặc định: lần thử CRF trước đây (với vihealthbert, cấp âm
tiết) đã làm WER xấu đi ngoài dự đoán (73.55 -> 73.77). Bản PhoBERT này bắt
đầu từ kiến trúc ĐƠN GIẢN NHẤT (linear classifier + cross-entropy), đo hiệu
quả thật trên validation trước, rồi mới cân nhắc CRF như 1 THỬ NGHIỆM
RIÊNG - không lặp lại sai lầm "giả định trước là phải tốt hơn".

Cần: layer2_tokenizer_utils.py (cùng thư mục) - đã test 0 lỗi lệch vị trí
trên 100 file input BTC thật.

Dữ liệu vào: thư mục chứa các file JSON gán nhãn, mỗi file 1 dict dạng
    {"text": "...", "entities": [{"text":.., "type":.., "position":[s,e]}, ...]}
(đúng định dạng batch "claude_labeled_batch" đã dùng xuyên suốt dự án).

LƯU Ý QUAN TRỌNG chưa kiểm chứng được trong sandbox này (không có
GPU/mạng tới HuggingFace) - PHẢI tự kiểm tra trên Colab TRƯỚC KHI train
toàn bộ:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("vinai/phobert-base")
    print(tok.tokenize("chẩn_đoán"))   # kỳ vọng ra 1-2 subword hợp lý
    print(tok.tokenize("Chlorpheniramine"))
Nếu PhoBERT tokenize "chẩn_đoán" thành quá nhiều mảnh vụn/không nhận diện
được dấu "_", báo lại ngay để điều chỉnh trước khi tốn thời gian train.

Cài đặt: pip install pyvi transformers evaluate seqeval
Chạy: python3 layer2_finetune_phobert.py
"""

import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
import evaluate

from layer2_tokenizer_utils import word_tokenize_with_offsets

# Sửa các đường dẫn/hằng số này trước khi chạy trên Colab
LABELED_DIR = "/content/drive/MyDrive/btc/claude_labeled_merged"
# File JSON liệt kê tên các file PHẢI luôn nằm trong validation (vd 15 file
# trong 100 file giống văn phong BTC nhất - xem layer2_split_target100.py).
# Không bắt buộc phải tồn tại: nếu không thấy file này, script chạy như cũ
# (chia train/val hoàn toàn ngẫu nhiên, không ép gì cả).
FORCE_VAL_LIST_PATH = "/content/drive/MyDrive/btc/force_val_files.json"
# THỬ NGHIỆM: đổi từ "vinai/phobert-base" sang "vinai/phobert-large" (model
# lớn hơn, cùng kiến trúc - PhoBertForTokenClassification tự lấy đúng
# hidden_size từ config nên KHÔNG cần sửa gì khác trong code). Chưa có bằng
# chứng model lớn hơn cho WER tốt hơn - PHẢI đo lại trên HOLD_OUT_DIR trước
# khi quyết định giữ, so với baseline phobert-base đã xác nhận (ĐÚNG 122 /
# BỎ SÓT 48 / NHẦM LOẠI 3 / LỆCH RANH GIỚI 41 / DTHUA 115, WER thật 66.394).
MODEL_NAME = "vinai/phobert-large"
# Đổi tên thư mục output (KHÔNG ghi đè checkpoint phobert-base đã có kết quả
# thật) - để còn so sánh trước/sau, không mất đường lui nếu phobert-large
# không tốt hơn.
OUTPUT_DIR = "/content/drive/MyDrive/btc_backup/phobert-large-ner-finetuned"
VAL_RATIO = 0.1
NUM_EPOCHS = 20
# phobert-large ~355M tham số (so với ~135M của base) - tốn VRAM/thời gian
# hơn nhiều. Nếu gặp lỗi CUDA out of memory trên Colab, giảm BATCH_SIZE
# xuống 8 hoặc 4 trước (KHÔNG đổi kiến trúc gì khác).
BATCH_SIZE = 16
LEARNING_RATE = 3e-5
MAX_LENGTH = 256
SEED = 42

ASCII_LABEL = {
    "TRIỆU_CHỨNG": "TRIEUCHUNG",
    "CHẨN_ĐOÁN": "CHANDOAN",
    "THUỐC": "THUOC",
    "TÊN_XÉT_NGHIỆM": "TENXETNGHIEM",
    "KẾT_QUẢ_XÉT_NGHIỆM": "KETQUAXETNGHIEM",
}
ALL_BIO_LABELS = ["O"]
for _code in ["TRIEUCHUNG", "CHANDOAN", "THUOC", "TENXETNGHIEM", "KETQUAXETNGHIEM"]:
    ALL_BIO_LABELS += [f"B-{_code}", f"I-{_code}"]
LABEL2ID = {l: i for i, l in enumerate(ALL_BIO_LABELS)}
ID2LABEL = {i: l for i, l in enumerate(ALL_BIO_LABELS)}

seqeval = evaluate.load("seqeval")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_phobert_form(word_text):
    """PhoBERT được pretrain trên văn bản đã tách từ, nối âm tiết bằng '_'
    (vd 'chẩn_đoán'). word_tokenize_with_offsets trả về text GỐC (có thể
    chứa khoảng trắng thật, vd 'chẩn đoán') để giữ đúng vị trí ký tự - nên
    trước khi đưa vào tokenizer PhoBERT phải đổi khoảng trắng NỘI BỘ của 1
    từ thành '_'. CHỈ ảnh hưởng bản đưa vào model, KHÔNG đụng đến text gốc
    hay position ở bất kỳ đâu khác."""
    return word_text.replace(" ", "_")


def word_level_bio_from_entities(text, entities):
    """Chuyển entity (character position) thành nhãn BIO CẤP TỪ (dùng
    word_tokenize_with_offsets). Từ nào overlap với entity (dù chỉ 1 phần)
    được gán nhãn của entity đó: từ đầu tiên overlap = B-, các từ sau = I-.
    Nếu 2 entity chồng lấn nhau (không nên xảy ra với schema hiện tại vì
    mỗi ký tự chỉ thuộc 1 loại khái niệm), entity đến sau trong list sẽ
    ghi đè - cần đảm bảo dữ liệu gán nhãn không có chồng lấn thật."""
    words = word_tokenize_with_offsets(text)
    labels = ["O"] * len(words)
    for ent in entities:
        code = ASCII_LABEL.get(ent["type"])
        if code is None:
            continue
        s, e = ent["position"]
        first = True
        for i, (ws, we, _wt) in enumerate(words):
            if we <= s or ws >= e:
                continue
            labels[i] = ("B-" if first else "I-") + code
            first = False
    return words, labels


def load_labeled_files(labeled_dir):
    """Đọc toàn bộ file JSON gán nhãn (định dạng {"text":..,"entities":[..]})
    trong labeled_dir, trả về list dict {"file","words","labels"}. Bỏ qua
    lặng lẽ file lỗi/thiếu field (in số liệu tổng kết ở main() để bạn biết
    có bị bỏ sót nhiều không)."""
    rows, skipped = [], 0
    for fname in sorted(os.listdir(labeled_dir)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(labeled_dir, fname)
        try:
            data = json.load(open(path, encoding="utf-8"))
        except Exception:
            skipped += 1
            continue
        text = data.get("text")
        entities = data.get("entities")
        if not text or entities is None:
            skipped += 1
            continue
        words, labels = word_level_bio_from_entities(text, entities)
        if not words:
            skipped += 1
            continue
        rows.append({"file": fname, "words": [w[2] for w in words], "labels": labels})
    if skipped:
        print(f"  (bỏ qua {skipped} file lỗi/thiếu field)")
    return rows


def group_split_by_file(rows, test_ratio=VAL_RATIO, seed=SEED, force_val_files=None):
    """Tách train/val theo FILE GỐC (không theo dòng/đoạn) để tránh rò rỉ
    dữ liệu - đúng nguyên tắc đã dùng xuyên suốt dự án.

    force_val_files (tuỳ chọn): set/list tên file (vd {"12.json", "47.json"})
    LUÔN được xếp vào validation, không phụ thuộc random - dùng để đảm bảo
    validation có đại diện của nhóm file quan trọng (vd 100 file giống văn
    phong BTC nhất) thay vì phó mặc hoàn toàn cho may rủi của random split.
    Phần rows còn lại vẫn chia ngẫu nhiên như cũ, với tỉ lệ đã trừ đi phần
    bị ép, để tổng tỉ lệ validation không bị lệch quá nhiều so với test_ratio."""
    force_val_files = set(force_val_files or [])
    groups = {}
    for idx, row in enumerate(rows):
        groups.setdefault(row["file"], []).append(idx)

    forced_keys = [k for k in groups if k in force_val_files]
    rest_keys = [k for k in groups if k not in force_val_files]
    random.Random(seed).shuffle(rest_keys)

    val_idx = []
    for k in forced_keys:
        val_idx.extend(groups[k])
    forced_count = len(val_idx)

    target = max(0, int(round(len(rows) * test_ratio)) - forced_count)
    train_idx, count = [], 0
    for k in rest_keys:
        if count < target:
            val_idx.extend(groups[k])
            count += len(groups[k])
        else:
            train_idx.extend(groups[k])
    return [rows[i] for i in train_idx], [rows[i] for i in val_idx]


class PhoBertNERDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=MAX_LENGTH):
        self.examples = []
        cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
        for row in rows:
            input_ids = [cls_id] if cls_id is not None else []
            word_positions, word_labels = [], []
            for word_text, label in zip(row["words"], row["labels"]):
                piece_ids = tokenizer.encode(to_phobert_form(word_text), add_special_tokens=False)
                if not piece_ids:
                    continue
                if len(input_ids) + len(piece_ids) >= max_length - 1:
                    break
                word_positions.append(len(input_ids))  # vị trí subword ĐẦU TIÊN của từ này
                word_labels.append(LABEL2ID[label])
                input_ids.extend(piece_ids)
            if sep_id is not None:
                input_ids.append(sep_id)
            if not word_positions:
                continue
            self.examples.append(
                {"input_ids": input_ids, "word_positions": word_positions, "word_labels": word_labels}
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def collate_fn(batch, pad_token_id):
    max_len = max(len(b["input_ids"]) for b in batch)
    max_words = max(len(b["word_positions"]) for b in batch)

    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    word_positions = torch.zeros((len(batch), max_words), dtype=torch.long)
    word_labels = torch.full((len(batch), max_words), -100, dtype=torch.long)
    word_mask = torch.zeros((len(batch), max_words), dtype=torch.bool)

    for i, b in enumerate(batch):
        L, W = len(b["input_ids"]), len(b["word_positions"])
        input_ids[i, :L] = torch.tensor(b["input_ids"])
        attention_mask[i, :L] = 1
        word_positions[i, :W] = torch.tensor(b["word_positions"])
        word_labels[i, :W] = torch.tensor(b["word_labels"])
        word_mask[i, :W] = True

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "word_positions": word_positions,
        "word_labels": word_labels,
        "word_mask": word_mask,
    }


class PhoBertForTokenClassification(nn.Module):
    def __init__(self, model_name_or_path, num_labels):
        super().__init__()
        self.num_labels = num_labels
        self.bert = AutoModel.from_pretrained(model_name_or_path)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def get_emissions(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(outputs[0]))  # (batch, seq_len_subword, num_labels)

    def forward(self, input_ids, attention_mask, word_positions, word_mask, word_labels=None):
        emissions = self.get_emissions(input_ids, attention_mask)  # (B, L, C)
        batch_size, max_words = word_positions.shape
        batch_idx = torch.arange(batch_size, device=emissions.device).unsqueeze(1).expand(-1, max_words)
        gathered = emissions[batch_idx, word_positions]  # (B, max_words, C)

        if word_labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            return loss_fct(gathered.view(-1, self.num_labels), word_labels.view(-1))
        else:
            return gathered.argmax(dim=-1)  # (B, max_words)

    def save_pretrained_dir(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        self.bert.save_pretrained(out_dir)
        torch.save(
            {"classifier_state_dict": self.classifier.state_dict(), "num_labels": self.num_labels},
            os.path.join(out_dir, "classifier_state.pt"),
        )

    @classmethod
    def from_pretrained_dir(cls, model_dir, num_labels):
        """Dùng ở layer2_export_phobert.py để load lại model đã train."""
        model = cls(model_dir, num_labels)
        ckpt = torch.load(os.path.join(model_dir, "classifier_state.pt"), map_location="cpu")
        model.classifier.load_state_dict(ckpt["classifier_state_dict"])
        return model


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_true, all_pred = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds = model(batch["input_ids"], batch["attention_mask"], batch["word_positions"], batch["word_mask"])
        for i in range(preds.shape[0]):
            n_words = int(batch["word_mask"][i].sum().item())
            true_labels = [ID2LABEL[l.item()] for l in batch["word_labels"][i][:n_words]]
            pred_labels = [ID2LABEL[p.item()] for p in preds[i][:n_words]]
            all_true.append(true_labels)
            all_pred.append(pred_labels)
    return seqeval.compute(predictions=all_pred, references=all_true)


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dùng device: {device}")

    if not os.path.isdir(LABELED_DIR):
        print(f"LỖI: không tìm thấy '{LABELED_DIR}' - sửa LABELED_DIR ở đầu file.")
        return

    print(f"Đọc dữ liệu gán nhãn từ {LABELED_DIR} ...")
    rows = load_labeled_files(LABELED_DIR)
    print(f"Đọc được {len(rows)} file gán nhãn hợp lệ")

    force_val_files = set()
    if os.path.isfile(FORCE_VAL_LIST_PATH):
        force_val_files = set(json.load(open(FORCE_VAL_LIST_PATH, encoding="utf-8")))
        print(f"Ép {len(force_val_files)} file luôn vào validation (giống văn phong BTC "
              f"nhất - xem layer2_split_target100.py): {sorted(force_val_files)}")

    train_rows, val_rows = group_split_by_file(rows, force_val_files=force_val_files)
    print(f"Train: {len(train_rows)} | Validation: {len(val_rows)} (chia theo file gốc)")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = PhoBertNERDataset(train_rows, tokenizer)
    val_ds = PhoBertNERDataset(val_rows, tokenizer)
    pad_id = tokenizer.pad_token_id or 0
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate_fn(b, pad_id)
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id)
    )

    model = PhoBertForTokenClassification(MODEL_NAME, len(ALL_BIO_LABELS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    best_f1 = -1.0
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(
                batch["input_ids"], batch["attention_mask"], batch["word_positions"], batch["word_mask"],
                word_labels=batch["word_labels"],
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            if step % 20 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss={loss.item():.4f}")

        metrics = evaluate_model(model, val_loader, device)
        f1 = metrics["overall_f1"]
        print(
            f"== Epoch {epoch}: train_loss_avg={total_loss/len(train_loader):.4f} "
            f"val_precision={metrics['overall_precision']:.4f} val_recall={metrics['overall_recall']:.4f} "
            f"val_f1={f1:.4f} =="
        )
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained_dir(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            print(f"-> F1 tốt nhất mới ({f1:.4f}), đã lưu vào {OUTPUT_DIR}/")

    print(f"\nXong. F1 tốt nhất trên validation: {best_f1:.4f}. Model đã lưu tại {OUTPUT_DIR}/")
    print("Dùng layer2_export_phobert.py để chạy inference trên 100 file input BTC.")


if __name__ == "__main__":
    main()
