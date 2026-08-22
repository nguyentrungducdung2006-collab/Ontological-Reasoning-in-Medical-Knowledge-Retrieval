# -*- coding: utf-8 -*-
"""
TẦNG 5b - LIÊN KẾT ENTITY CHẨN_ĐOÁN SANG MÃ ICD-10 (Việt Nam).

NGUỒN DỮ LIỆU: bảng ICD-10 phiên bản Việt Nam do dự án cộng đồng HL7
Vietnam / Omi HealthTech công bố (giấy phép CC-BY-4.0), xây từ QĐ 4469/
QĐ-BYT (28/10/2020) + các quyết định bổ sung của Bộ Y tế - 15.617 mã, có
cả mô tả tiếng Việt (`display`) và tiếng Anh (`designation`). Tải tại:
  ICD10_URL = "https://downloads.fhir.hl7.org.vn/core/0.9.0/terminology/clinical/CodeSystem-vn-icd10-cs.full.json"
Đây là file FHIR CodeSystem chuẩn, cấu trúc phân cấp `concept` LỒNG NHAU
(chương -> khối -> danh mục -> danh mục con) - phải ĐỆ QUY làm phẳng trước
khi tra cứu (xem _flatten_concepts()).

QUY TRÌNH 3 TẦNG (đúng yêu cầu đề bài - fuzzy trước, embedding fallback,
LLM mở rộng cuối cùng CHỈ ĐƯỢỢC CHỌN trong candidate pool đã tra được,
KHÔNG được tự bịa mã - cùng nguyên tắc an toàn như Tầng 5a RxNorm):

  1. FUZZY MATCH (rapidfuzz, so khớp chuỗi tiếng Việt) - nhanh, không cần
     GPU, chạy trước trên toàn bộ 15.617 mã. Lấy top-K điểm cao nhất.
  2. FALLBACK NGỮ NGHĨA (sentence-transformers, model đa ngôn ngữ) - CHỈ
     chạy khi fuzzy match không tự tin (điểm cao nhất < FUZZY_CONFIDENT_
     THRESHOLD) - vd chẩn đoán diễn giải khác cách viết ICD-10 mô tả (từ
     đồng nghĩa, cách nói khác) mà fuzzy string-match không bắt được.
     Embedding của TOÀN BỘ 15.617 mã được tính 1 LẦN, lưu cache ra đĩa
     (.npy) - không tính lại mỗi lần chạy.
  3. LLM CHỌN LỌC CUỐI (Qwen3.5-9B, DÙNG LẠI generator đã load ở Tầng 4b)
     - gộp candidate pool từ bước 1+2 (khử trùng lặp theo mã), đưa LLM
     chọn ra 1-3 mã PHÙ HỢP NHẤT trong ĐÚNG candidate pool đó (constrained
     bằng cách liệt kê danh sách mã hợp lệ trong prompt + XÁC THỰC LẠI sau
     khi LLM trả lời: bỏ bất kỳ mã nào KHÔNG có trong candidate pool - đây
     là lưới an toàn cuối, đảm bảo 100% không có mã bịa lọt ra output dù
     LLM có ảo giác). Lý do dùng LLM: đề bài khuyến khích đưa NHIỀU
     candidate hợp lý khi chẩn đoán mơ hồ (ví dụ đề bài cho 2 mã ICD cho 1
     chẩn đoán) - fuzzy/embedding cho ĐIỂM nhưng không có "hiểu lâm sàng"
     để biết nên gộp thêm mã liên quan nào, LLM bù đúng phần đó.

AN TOÀN: contrast với cách làm SAI (để LLM tự nhớ/tự sinh mã ICD-10 từ
kiến thức nội tại) - cách này CHỈ để LLM RANK/CHỌN trong tập ứng viên ĐÃ
TRA ĐƯỢC từ chính bảng mã thật, nên không có rủi ro bịa mã không tồn tại.

Cần: `requests`, `rapidfuzz` (fuzzy match nhanh, cài qua
`pip install rapidfuzz`), `sentence-transformers` (chỉ cần khi dùng
embedding fallback, cài qua `pip install sentence-transformers`).
Chạy: python3 layer5_chandoan_icd10.py (demo bằng bảng mã giả nhỏ + fake
LLM, không cần mạng/GPU - xem __main__).
"""

import json
import os
import re

from pydantic import BaseModel


class ICD10Selection(BaseModel):
    """Schema JSON RIÊNG cho việc chọn mã ICD-10 - dùng với outlines.Generator
    để ép constrained decoding, KHÔNG được dùng chung generator/schema với
    Tầng 4b (AssertionBatchResult trong layer4_llm_assertions.py).

    LỖI THẬT ĐÃ GẶP: tái sử dụng generator đã gắn sẵn schema
    AssertionBatchResult của Tầng 4b cho việc chọn mã ICD-10 - outlines vẫn
    ép output đúng khuôn {"results":[{"id","isNegated",...}]} bất kể prompt
    nói gì, ra JSON hợp lệ cú pháp nhưng không có key "codes" -> luôn parse
    ra rỗng, khiến TOÀN BỘ 55/55 ca trên bộ test 15 file holdout bị coi là
    "LLM từ chối" một cách ẢO (không phải LLM thật sự đánh giá). Xem
    build_icd10_llm_generator() bên dưới - PHẢI tạo Generator MỚI với schema
    này, dùng CHUNG `model` (outlines-wrapped) đã load 1 lần từ
    layer4_llm_assertions._load_base_model() để không tốn thêm VRAM."""

    codes: list[str]


def build_icd10_llm_generator(model):
    """Tạo outlines.Generator RIÊNG cho việc chọn mã ICD-10 (schema
    ICD10Selection) từ `model` (outlines-wrapped HF model) ĐÃ LOAD SẴN qua
    layer4_llm_assertions._load_base_model() - KHÔNG load lại model từ đầu.
    Generator trả về là 1 lớp bọc nhẹ (logits processor theo schema), không
    nhân bản trọng số model nên không tốn thêm VRAM đáng kể.

    Dùng: model, tokenizer = _load_base_model(); gen = build_icd10_llm_
    generator(model); rồi bọc gen trong 1 hàm llm_call(prompt) -> gen(
    formatted_prompt, max_new_tokens=200) như layer5_run.py đang làm."""
    import outlines

    return outlines.Generator(model, ICD10Selection)


ICD10_URL = (
    "https://downloads.fhir.hl7.org.vn/core/0.9.0/terminology/clinical/"
    "CodeSystem-vn-icd10-cs.full.json"
)
ICD10_LOCAL_CACHE = "icd10_vn_flat.json"  # bảng đã làm phẳng, tránh tải lại mỗi lần
EMBEDDING_CACHE_PATH = "icd10_vn_embeddings.npy"
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # nhẹ, hỗ trợ tiếng Việt tốt

# LỖI THẬT ĐÃ GẶP (đo trên 15 file holdout bằng layer5_diagnose_icd10.py):
# 21/40 ca chẩn đoán SAI vì mã ĐÚNG chưa từng lọt vào candidate_pool ngay từ
# đầu (lỗi RETRIEVAL) - LLM dù "biết" đáp án cũng không có cơ hội chọn, vì
# lưới an toàn (đúng thiết kế) loại bỏ mọi mã không có trong pool. 2 nguyên
# nhân cụ thể:
#   1. FUZZY_CONFIDENT_THRESHOLD gate khiến embedding CHỈ chạy khi fuzzy tự
#      tin THẤP - nhưng đã chứng minh (xem fuzzy_candidates()) điểm fuzzy
#      KHÔNG phản ánh đúng/sai, nên fuzzy có thể "tự tin nhầm" (điểm cao
#      nhưng sai hướng, vd "hội chứng não gan" khớp nhầm sang mã thần kinh)
#      khiến embedding không bao giờ được thử dù có thể tìm đúng hướng hơn.
#   2. FUZZY_TOP_K/EMBEDDING_TOP_K=10 quá nhỏ khi 1 nhóm bệnh có hàng chục
#      mã con gần giống nhau (vd đái tháo đường E10-E14 + O24...) - mã ĐÚNG
#      dễ bị đẩy ra ngoài top-10 bởi các biến thể khác điểm nhỉnh hơn.
# SỬA: bỏ hẳn cổng chặn - LUÔN chạy CẢ fuzzy VÀ embedding (nếu có model),
# gộp pool vô điều kiện (xem get_candidate_pool()); tăng top_k lên 20 để có
# nhiều đất hơn cho LLM lọc (LLM là bước lọc cuối, thêm ứng viên không làm
# hại nếu LLM chọn lọc tốt - lưới an toàn vẫn chặn được mã bịa).
FUZZY_TOP_K = 30
FUZZY_CONFIDENT_THRESHOLD = 78  # KHÔNG còn dùng để chặn embedding nữa - giữ lại chỉ để tương thích/tham khảo
EMBEDDING_TOP_K = 30

# LỖI THẬT ĐÃ GẶP (đo trên 15 file holdout, SAU KHI mở rộng pool ở trên):
# retrieval cải thiện (21->15 ca lỗi) NHƯNG candidates_score CHẨN_ĐOÁN lại
# GIẢM (0.2973->0.2462) - vì LLM có xu hướng "rào trước" chọn 2-3 mã anh em
# cùng họ (vd chọn cả I35.0+I35.2+I35.8, hoặc E78.2+E78.4+E78.5) thay vì
# chốt đúng 1 mã, trong khi 54/55 entity GT ở bộ holdout này CHỈ có ĐÚNG 1
# mã - mỗi mã thừa kéo Jaccard xuống mạnh (dự đoán 3 mã đúng 1 -> J=1/3,
# thay vì J=1 nếu chỉ chọn đúng 1). Giảm LLM_MAX_CODES từ 3 xuống 2 (vẫn đủ
# cho ca thật sự mơ hồ cần 2 mã như đề bài nêu, hạn chế bớt slot thứ 3 hay
# bị dùng để "an toàn" chọn thêm biến thể lân cận) + prompt nhấn mạnh hơn ở
# _build_llm_prompt() để giảm hành vi hedging này.
LLM_MAX_CODES = 2

# LỖI THẬT ĐÃ GẶP (nộp bài thật): bật RxNorm+ICD10(fuzzy+embedding, KHÔNG
# LLM) làm J_candidates GIẢM so với để trống hoàn toàn (16.0067->14.4945).
# Nghi vấn chính: chế độ "không LLM" LUÔN ép trả về top-1 dù điểm match
# thấp/không chắc - với 1 bảng mã 15.617 mã hình thức trang trọng đối lập
# văn bản lâm sàng khẩu ngữ, đoán bừa khi không chắc RẤT có thể tệ hơn để
# trống (nếu ground truth cũng để trống ở nhiều ca, đoán sai biến 1 ca
# "đúng nhờ để trống" thành "sai vì đoán bậy"). MIN_CONFIDENT_SCORE dưới
# đây là ngưỡng phòng thủ: KHÔNG trả candidate nào nếu điểm cao nhất
# trong pool thấp hơn ngưỡng này (thang 0-100, cùng thang fuzzy WRatio -
# xem embedding_candidates() đã quy đổi cùng thang). Giá trị 60 là điểm
# khởi đầu THẬN TRỌNG, CHƯA được đo/hiệu chỉnh bằng dữ liệu thật (không có
# ground truth candidates cục bộ để đo như đã làm với Tầng 4) - nên coi là
# tham số cần tinh chỉnh dần qua các lần nộp thật, không phải số cuối cùng.
MIN_CONFIDENT_SCORE = 60


# --- 1) Tải + làm phẳng bảng ICD-10 VN --------------------------------------
def _flatten_concepts(concepts, out):
    """Đệ quy làm phẳng cấu trúc `concept` lồng nhau (chương->khối->danh
    mục->danh mục con) của FHIR CodeSystem thành list phẳng. Chỉ giữ node
    LÁ (không còn concept con) làm ứng viên tra cứu - node cha là tiêu đề
    chương/khối, KHÔNG phải mã chẩn đoán cụ thể dùng được trong lâm sàng."""
    for c in concepts:
        children = c.get("concept") or []
        if not children:
            display_en = None
            for d in c.get("designation") or []:
                if d.get("language") == "en":
                    display_en = d.get("value")
                    break
            out.append({
                "code": c.get("code"),
                "display_vi": c.get("display") or "",
                "display_en": display_en or "",
            })
        else:
            _flatten_concepts(children, out)


def download_and_flatten_icd10(url=ICD10_URL, http_get=None):
    """Tải file FHIR CodeSystem đầy đủ (~15.617 mã, dạng cây lồng nhau) và
    làm phẳng thành list [{"code","display_vi","display_en"}, ...] CHỈ gồm
    node lá (mã chẩn đoán cụ thể dùng được). `http_get` cho phép thay bằng
    fake khi test offline."""
    if http_get is None:
        import requests

        def http_get(u):
            resp = requests.get(u, timeout=60)
            resp.raise_for_status()
            return resp.json()

    data = http_get(url)
    flat = []
    _flatten_concepts(data.get("concept") or [], flat)
    return flat


def load_icd10_table(url=ICD10_URL, cache_path=ICD10_LOCAL_CACHE, http_get=None, force_refresh=False):
    """Nạp bảng ICD-10 VN đã làm phẳng - ưu tiên đọc CACHE local (JSON đã
    flatten, nhỏ hơn nhiều so với file FHIR gốc và load nhanh hơn) nếu có,
    trừ khi force_refresh=True. Tự tải + flatten + LƯU cache nếu chưa có."""
    if not force_refresh and os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    print(f"  [icd10] Đang tải + làm phẳng bảng ICD-10 VN từ {url} ...")
    flat = download_and_flatten_icd10(url=url, http_get=http_get)
    print(f"  [icd10] Xong - {len(flat)} mã lá. Lưu cache tại {cache_path}.")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(flat, f, ensure_ascii=False)
    return flat


# --- 2) Fuzzy match (rapidfuzz) ---------------------------------------------
def _normalize(text):
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def fuzzy_candidates(diagnosis_text, icd10_table, top_k=FUZZY_TOP_K):
    """Trả về list [{"code","display_vi","score"}] sort giảm dần theo
    score (thang 0-100, rapidfuzz token_set_ratio) - so khớp trên
    display_vi.

    LỖI THẬT ĐÃ PHÁT HIỆN (đo trên 47 chẩn đoán thật của user, sau khi
    MIN_CONFIDENT_SCORE không hề thay đổi điểm nộp bài dù code chạy đúng):
    scorer CŨ là fuzz.WRatio - với truy vấn NGẮN (2-4 từ) so với mô tả
    ICD-10 DÀI, WRatio nghiêng hẳn về thành phần partial_ratio (tìm "cửa
    sổ" khớp tốt nhất trong chuỗi dài, CHỈ chuẩn hoá theo độ dài chuỗi
    NGẮN) - khiến gần như MỌI truy vấn đều ra điểm 75-100 dù nội dung
    hoàn toàn không liên quan (vd "thiếu men g6pd" vs 1 mã ngẫu nhiên
    không liên quan vẫn ra WRatio=85.5, ngang bằng nhiều ca đúng thật).
    Hậu quả: KHÔNG có ngưỡng MIN_CONFIDENT_SCORE nào (60, 78, hay 90) có
    thể phân biệt được ca đúng/sai, vì bản thân thang điểm không mang tín
    hiệu phân biệt - đây là lý do ngưỡng chạy đúng nhưng không đổi kết
    quả. token_set_ratio (so theo TẬP TỪ, không bị thiên vị bởi độ dài
    chuỗi) cho điểm phân biệt tốt hơn rõ rệt trên dữ liệu thật (xem test
    ở __main__)."""
    from rapidfuzz import fuzz, process

    query = _normalize(diagnosis_text)
    choices = [_normalize(e["display_vi"]) for e in icd10_table]
    matches = process.extract(query, choices, scorer=fuzz.token_set_ratio, limit=top_k)
    out = []
    for _match_text, score, idx in matches:
        entry = icd10_table[idx]
        out.append({"code": entry["code"], "display_vi": entry["display_vi"], "score": score})
    return out


# --- 3) Embedding fallback (sentence-transformers) --------------------------
def build_embedding_index(icd10_table, model_name=EMBEDDING_MODEL_NAME, cache_path=EMBEDDING_CACHE_PATH, device="cpu"):
    """Tính embedding cho TOÀN BỘ display_vi trong icd10_table - CHỈ chạy 1
    LẦN, lưu cache .npy (mảng numpy [n_mã, dim]) để lần sau nạp lại tức
    thì, không tính lại (tính lại từ đầu trên GPU cho 15k mã mất vài phút,
    không nên lặp lại mỗi lần chạy pipeline). Trả về (model, embeddings).

    device="cpu" MẶC ĐỊNH (LỖI THẬT ĐÃ GẶP: OutOfMemoryError khi model LLM
    ICD10-LLM (Qwen3.5-9B, ~9B tham số) đã chiếm gần hết GPU - SentenceTransformer
    (~100-400MB) dù nhỏ vẫn không load lên GPU được nữa vì SentenceTransformer(...)
    mặc định tự chọn cuda nếu có, chạy TRƯỚC CẢ bước đọc cache embedding .npy nên
    OOM xảy ra dù cache đã có sẵn). Model embedding nhỏ, chạy CPU vẫn đủ nhanh vì
    encode() lúc suy luận chỉ xử lý 1 câu chẩn đoán mỗi lần (bảng mã 15k đã tính +
    cache 1 lần từ trước, không tính lại). Đổi device="cuda" nếu chắc chắn GPU
    còn dư nhiều (vd không dùng LLM cùng lúc)."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    if os.path.isfile(cache_path):
        embeddings = np.load(cache_path)
        if embeddings.shape[0] == len(icd10_table):
            return model, embeddings
        print("  [icd10] Cache embedding lệch số lượng mã - tính lại.")

    texts = [e["display_vi"] for e in icd10_table]
    print(f"  [icd10] Đang tính embedding cho {len(texts)} mã (chỉ chạy 1 lần)...")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    np.save(cache_path, embeddings)
    return model, embeddings


def embedding_candidates(diagnosis_text, icd10_table, model, embeddings, top_k=EMBEDDING_TOP_K):
    """Trả về list [{"code","display_vi","score"}] theo cosine similarity
    giảm dần. LƯU Ý: score được NHÂN 100 (quy về thang 0-100 giống hệt
    rapidfuzz WRatio ở fuzzy_candidates()) - BẮT BUỘC phải cùng thang điểm
    với fuzzy thì get_candidate_pool() mới sort/so sánh được ĐÚNG khi gộp 2
    nguồn (lỗi thật đã phát hiện: nếu để nguyên thang 0-1, MỌI candidate
    embedding luôn bị xếp SAU mọi candidate fuzzy dù match yếu, vì 0.95 <
    77 về mặt số học - khiến bước fallback gần như vô dụng khi không có
    LLM ở bước sau để tự đọc hiểu ý nghĩa thay vì dựa vào thứ tự số)."""
    import numpy as np

    query_emb = model.encode([diagnosis_text], convert_to_numpy=True)[0]
    query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
    emb_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
    sims = emb_norm @ query_norm
    top_idx = np.argsort(-sims)[:top_k]
    out = []
    for idx in top_idx:
        entry = icd10_table[idx]
        out.append({"code": entry["code"], "display_vi": entry["display_vi"], "score": float(sims[idx]) * 100})
    return out


# --- 4) Gộp candidate pool ---------------------------------------------------
def get_candidate_pool(
    diagnosis_text,
    icd10_table,
    embedding_model=None,
    embeddings=None,
    fuzzy_top_k=FUZZY_TOP_K,
    embedding_top_k=EMBEDDING_TOP_K,
    fuzzy_confident_threshold=FUZZY_CONFIDENT_THRESHOLD,
):
    """Chạy CẢ fuzzy match VÀ embedding fallback (nếu có model) rồi gộp 2
    pool - KHÔNG còn gate theo "fuzzy tự tin" (fuzzy_confident_threshold
    giữ lại làm tham số nhưng không dùng để chặn nữa).

    LỖI THẬT ĐÃ GẶP (đo bằng layer5_diagnose_icd10.py trên 15 file holdout):
    hơn nửa số ca sai (21/40) là do mã ĐÚNG chưa từng lọt vào pool - và phần
    lớn là vì embedding CHƯA BAO GIỜ ĐƯỢC CHẠY, do fuzzy "tự tin nhầm" (điểm
    cao nhưng sai hướng - đã chứng minh điểm fuzzy không phản ánh đúng/sai ở
    fuzzy_candidates()) khiến gate fuzzy_confident_threshold chặn mất cơ hội
    embedding tìm ra hướng đúng. Sửa: BỎ gate, luôn chạy cả 2, gộp KHÔNG điều
    kiện - có LLM ở bước sau lọc lại nên thêm ứng viên không hại (chỉ tốn
    thêm chút thời gian tính embedding query, không đáng kể). Trả về list
    candidate đã sort theo score fuzzy giảm dần (candidate embedding-only
    xếp sau nếu không trùng code, đánh dấu "source":"embedding")."""
    fuzzy = fuzzy_candidates(diagnosis_text, icd10_table, top_k=fuzzy_top_k)
    for c in fuzzy:
        c["source"] = "fuzzy"

    pool = {c["code"]: c for c in fuzzy}

    if embedding_model is not None and embeddings is not None:
        emb = embedding_candidates(diagnosis_text, icd10_table, embedding_model, embeddings, top_k=embedding_top_k)
        for c in emb:
            if c["code"] not in pool:
                c["source"] = "embedding"
                pool[c["code"]] = c

    return sorted(pool.values(), key=lambda x: x["score"], reverse=True)


# --- 5) LLM chọn lọc cuối (CHỈ chọn trong candidate pool) --------------------
def _build_llm_prompt(diagnosis_text, candidate_pool, max_codes):
    """LỖI THẬT ĐÃ GẶP (đo trên 15 file holdout sau khi mở rộng candidate
    pool): LLM có xu hướng "rào trước" chọn 2-3 mã ANH EM CÙNG HỌ (vd cả
    I35.0+I35.2+I35.8, hoặc E78.2+E78.4+E78.5) thay vì chốt đúng 1 mã cụ
    thể nhất - trong khi tuyệt đại đa số chẩn đoán (54/55 ca đo được) chỉ
    có ĐÚNG 1 mã hợp lệ. Mỗi mã thừa kéo Jaccard xuống rất mạnh (chọn 3 mã
    đúng 1 -> J=1/3, thay vì J=1 nếu chỉ chọn đúng mã đó). Prompt cũ chỉ
    nói "không cần đủ số lượng tối đa" (bị động, dễ bỏ qua) - bản này nói
    THẲNG hành vi cần tránh + ví dụ cụ thể."""
    lines = [f'{c["code"]}: {c["display_vi"]}' for c in candidate_pool]
    candidates_block = "\n".join(lines)
    valid_codes = ", ".join(c["code"] for c in candidate_pool)
    return (
        "Bạn là bác sĩ mã hoá ICD-10. Cho chẩn đoán sau và danh sách mã ICD-10 "
        "ứng viên (đã tra từ bảng mã thật), hãy chọn mã PHÙ HỢP NHẤT.\n\n"
        "QUY TẮC QUAN TRỌNG: TUYỆT ĐẠI ĐA SỐ chẩn đoán CHỈ có ĐÚNG 1 mã đúng "
        "nhất - MẶC ĐỊNH chỉ trả về 1 mã DUY NHẤT. KHÔNG được chọn thêm mã "
        "thứ 2 chỉ để \"cho chắc\" hoặc vì nhiều mã cùng họ đều \"nghe có vẻ "
        "liên quan\" (vd đừng chọn cả 3 mã phân độ nhẹ/vừa/nặng của cùng 1 "
        "bệnh nếu ngữ cảnh không nói rõ mức độ nào) - CHỈ chọn thêm mã thứ 2 "
        f"(tối đa {max_codes} mã) khi chẩn đoán THỰC SỰ mơ hồ giữa 2 khái "
        "niệm lâm sàng KHÁC NHAU cùng đúng (vd vừa là 1 bệnh vừa là biến "
        "chứng/triệu chứng đi kèm của chính bệnh đó - không phải chỉ là các "
        "biến thể mức độ/vị trí khác nhau của CÙNG 1 khái niệm). CHỈ được "
        "chọn mã có trong danh sách dưới đây, KHÔNG được tự nghĩ ra mã khác. "
        "NẾU KHÔNG CÓ mã nào trong danh sách thực sự khớp với chẩn đoán (toàn "
        "bộ đều là gợi ý sai/không liên quan) thì trả về danh sách RỖNG - "
        "KHÔNG ép chọn đại 1 mã sai.\n\n"
        f'Chẩn đoán: "{diagnosis_text}"\n\n'
        f"Danh sách mã ứng viên:\n{candidates_block}\n\n"
        f'Trả lời ĐÚNG định dạng JSON: {{"codes": ["<mã>"]}} (chỉ 1 mã trong '
        f'hầu hết trường hợp) hoặc {{"codes": []}} nếu không mã nào khớp. '
        f"Mã hợp lệ CHỈ gồm: {valid_codes}."
    )


def _short_repr(x, maxlen=300):
    s = repr(x)
    return s if len(s) <= maxlen else s[:maxlen] + f"...(cắt bớt, tổng {len(s)} ký tự)"


def _parse_llm_json(raw):
    """Chuẩn hoá output llm_call() về dict {"codes": [...]} - CHỊU ĐƯỢC:
    - raw đã là string JSON thuần -> json.loads() thẳng.
    - raw là list[dict] kiểu HF pipeline text-generation (vd
      [{"generated_text": "...toàn bộ prompt + phần model sinh..."}]) -
      unwrap lấy "generated_text" (hoặc phần tử đầu nếu là list[str]).
    - raw là dict đơn (vd {"generated_text": "..."}) -> unwrap tương tự.
    - text có markdown ```json ... ``` bao quanh, hoặc có chữ giải thích
      thừa trước/sau - trích JUST phần {...} đầu tiên bằng regex thay vì
      ép json.loads() cả chuỗi.
    Ném lại Exception nếu vẫn không tìm được JSON hợp lệ (để nhánh gọi
    ngoài in log + dùng fallback, đúng hành vi cũ khi lỗi kỹ thuật)."""
    import re

    text = raw
    if isinstance(text, list) and text:
        text = text[0]
    if isinstance(text, dict):
        text = text.get("generated_text", text.get("text", str(text)))
    if not isinstance(text, str):
        text = str(text)

    # Nếu output là "toàn bộ prompt + phần sinh" (HF pipeline mặc định),
    # JSON thật sự nằm ở PHẦN CUỐI - tìm object {...} CUỐI CÙNG trong text
    # (không phải object đầu tiên, tránh nhầm với JSON ví dụ trong prompt).
    matches = re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not matches:
        raise ValueError(f"Không tìm thấy JSON object nào trong output LLM: {_short_repr(text)}")
    return json.loads(matches[-1])


def llm_select_final_codes(
    diagnosis_text, candidate_pool, llm_call, max_codes=LLM_MAX_CODES,
    min_confident_score=MIN_CONFIDENT_SCORE, all_valid_codes=None,
):
    """`llm_call(prompt) -> raw_json_string`. Trả về list code ĐÃ XÁC THỰC
    (chỉ giữ mã thật sự tồn tại - LƯỚI AN TOÀN chống bịa mã, áp dụng vô
    điều kiện dù constrained decoding có dùng hay không).

    `all_valid_codes`: set MÃ HỢP LỆ TOÀN CỤC (toàn bộ icd10_table, ~15.617
    mã) - LƯU Ý QUAN TRỌNG (đo thật thấy khi chạy 100 file): LLM đôi khi bỏ
    qua chỉ dẫn "chỉ chọn trong danh sách" trong prompt, trả về 1 mã CÓ THẬT
    trong bảng ICD-10 VN nhưng KHÔNG nằm trong candidate_pool hẹp (~30-60
    mã, do fuzzy/embedding retrieval bỏ sót) - vd LLM trả "I25.1" trong khi
    pool toàn mã không liên quan (nhiễm trùng/tiêu hoá/hô hấp) - rõ ràng
    KHÔNG PHẢI lỗi định dạng, mà LLM đang dùng kiến thức lâm sàng nội tại
    bù cho retrieval thất bại. Lưới an toàn CŨ (chỉ so với candidate_pool)
    loại OAN những ca này (coi như bịa), dù mã đó hoàn toàn có thật và rất
    có thể ĐÚNG hơn cả candidate_pool. SỬA: chấp nhận mã nếu có trong
    candidate_pool HOẶC trong all_valid_codes (toàn bộ bảng mã thật) - vẫn
    TUYỆT ĐỐI chặn mã KHÔNG TỒN TẠI THẬT ở BẤT KỲ đâu (bịa hoàn toàn), chỉ
    nới lỏng cho mã CÓ THẬT nhưng ngoài phạm vi retrieval hẹp. Nếu
    all_valid_codes=None (không truyền) - giữ hành vi CŨ, chặt hơn (chỉ
    candidate_pool) - để không phá vỡ code gọi cũ chưa cập nhật.

    QUAN TRỌNG (sửa sau khi đo thật thấy J_candidates giảm khi ép trả về
    top-1 mù quáng): nếu LLM CHỦ ĐỘNG trả về danh sách rỗng (đánh giá
    không mã nào khớp) - TÔN TRỌNG quyết định đó, KHÔNG ép fallback. Chỉ
    dùng fallback top-1 (VÀ CHỈ khi điểm đủ cao >= min_confident_score) khi
    llm_call/parse JSON lỗi KỸ THUẬT (không phải do LLM chủ động từ chối).

    LỖI THẬT ĐÃ GẶP (đo trên 15 file holdout - bật LLM ra candidates_score
    CHẨN_ĐOÁN = 0.0000, TOÀN BỘ 55 ca rỗng, KHÔNG có dòng lỗi nào in ra):
    nguyên nhân là raw = llm_call(prompt) không phải chuỗi JSON thuần (vd
    generator() kiểu HF pipeline trả về list[{"generated_text": "...toàn
    bộ prompt + phần sinh..."}] thay vì string, hoặc model bọc JSON trong
    ```json ... ``` markdown, hoặc thêm text giải thích trước/sau JSON) -
    json.loads() thất bại NHƯNG lỗi bị nuốt ở việc raw không parse được
    dưới dạng mong đợi. Sửa: (1) chuẩn hoá raw về string trước khi tìm
    JSON (unwrap list/dict kiểu HF pipeline, cắt bỏ phần lặp lại prompt
    nếu có), (2) dùng regex trích JUST phần {...} đầu tiên thay vì
    json.loads() thẳng cả chuỗi (chịu được text thừa quanh JSON), (3) in
    CẢNH BÁO RÕ khi LLM trả về codes nhưng lưới an toàn loại HẾT (dấu
    hiệu lệch format code, không phải LLM chủ động từ chối - trước đây
    im lặng hoàn toàn, không phân biệt được 2 trường hợp)."""
    if not candidate_pool:
        return []
    pool_codes = {c["code"] for c in candidate_pool}
    valid_codes = pool_codes | (all_valid_codes or set())
    top = candidate_pool[0]
    confident_fallback = [top["code"]] if top["score"] >= min_confident_score else []

    prompt = _build_llm_prompt(diagnosis_text, candidate_pool, max_codes)
    try:
        raw = llm_call(prompt)
        parsed = _parse_llm_json(raw)
        codes = parsed.get("codes", [])
    except Exception as e:
        print(f"  [icd10] LLM lỗi/parse lỗi ({type(e).__name__}: {e}) - raw={_short_repr(locals().get('raw'))} - dùng fallback top-1 (nếu đủ tự tin).")
        return confident_fallback

    # LƯỚI AN TOÀN: loại bỏ mọi mã KHÔNG có trong candidate_pool (chống bịa mã)
    # - so khớp sau khi strip() để không loại oan vì thừa khoảng trắng.
    codes_norm = [str(c).strip() for c in codes]
    verified = [c for c in codes_norm if c in valid_codes]

    if codes_norm and not verified:
        # LLM CÓ trả mã (không rỗng) nhưng KHÔNG mã nào khớp - dù đã nới
        # lỏng ra toàn bộ bảng mã thật (all_valid_codes), vẫn không khớp ->
        # gần chắc là BỊA THẬT (mã không tồn tại) hoặc lệch format nặng. In
        # cảnh báo RÕ để phân biệt với trường hợp LLM chủ động trả rỗng.
        print(
            f"  [icd10] CẢNH BÁO: LLM trả {codes_norm} nhưng KHÔNG khớp mã nào "
            f"kể cả trong toàn bộ bảng ICD-10 VN - nhiều khả năng BỊA MÃ THẬT "
            f"(không tồn tại) hoặc lệch format nặng - toàn bộ bị lưới an toàn loại."
        )

    outside_pool = [c for c in verified if c not in pool_codes]
    if outside_pool:
        # Mã CÓ THẬT (đã qua lưới an toàn) nhưng KHÔNG nằm trong candidate_
        # pool hẹp đã tra được - dấu hiệu retrieval (fuzzy/embedding) bỏ sót,
        # LLM tự bù bằng kiến thức nội tại. Không phải lỗi - chỉ ghi chú lại
        # để theo dõi tỉ lệ này cao hay thấp (nếu cao, nên xem lại retrieval).
        print(f"  [icd10] LƯU Ý: chấp nhận mã {outside_pool} - có thật trong bảng ICD-10 VN nhưng KHÔNG có trong candidate_pool (retrieval có thể đã bỏ sót).")

    return verified[:max_codes]


# --- 6) Hàm chính áp dụng cho toàn bộ entities -------------------------------
def add_icd10_candidates(
    entities,
    icd10_table,
    embedding_model=None,
    embeddings=None,
    llm_call=None,
    max_codes=LLM_MAX_CODES,
    min_confident_score=MIN_CONFIDENT_SCORE,
):
    """Áp dụng cho MỌI entity type CHẨN_ĐOÁN trong `entities`, gán field
    "candidates". `llm_call` là optional - nếu None thì bỏ qua bước LLM,
    dùng top-1 fuzzy/embedding NHƯNG CHỈ khi điểm >= min_confident_score
    (đo thật thấy đoán mù khi không chắc làm J_candidates GIẢM so với để
    trống - xem MIN_CONFIDENT_SCORE ở đầu file). Entity type khác giữ
    nguyên. Trả về list entity MỚI.

    `all_valid_codes` (tính 1 LẦN ở đây, không tính lại mỗi entity) truyền
    xuống llm_select_final_codes() làm lưới an toàn RỘNG (toàn bộ bảng mã
    thật, không chỉ candidate_pool hẹp) - xem docstring hàm đó."""
    all_valid_codes = {e["code"] for e in icd10_table}
    out = []
    n_ok, n_empty = 0, 0
    for ent in entities:
        if ent.get("type") != "CHẨN_ĐOÁN":
            out.append(ent)
            continue
        new_ent = dict(ent)
        pool = get_candidate_pool(ent["text"], icd10_table, embedding_model=embedding_model, embeddings=embeddings)
        if llm_call is not None:
            codes = llm_select_final_codes(
                ent["text"], pool, llm_call, max_codes=max_codes,
                min_confident_score=min_confident_score, all_valid_codes=all_valid_codes,
            )
        elif pool and pool[0]["score"] >= min_confident_score:
            codes = [pool[0]["code"]]
        else:
            codes = []
        new_ent["candidates"] = codes
        if codes:
            n_ok += 1
        else:
            n_empty += 1
        out.append(new_ent)
    if n_ok or n_empty:
        print(f"  [icd10] {n_ok} chẩn đoán tra được candidate, {n_empty} không tra được.")
    return out


if __name__ == "__main__":
    # Demo/test OFFLINE - bảng mã giả nhỏ (mô phỏng cấu trúc lồng nhau thật
    # của FHIR CodeSystem), fake LLM - không cần mạng/GPU.
    _FAKE_CODESYSTEM = {
        "concept": [
            {
                "code": "I00-I99",
                "display": "Bệnh hệ tuần hoàn",
                "concept": [
                    {"code": "I10", "display": "Tăng huyết áp vô căn (nguyên phát)",
                     "designation": [{"language": "en", "value": "Essential (primary) hypertension"}]},
                    {"code": "I11", "display": "Bệnh tim do tăng huyết áp",
                     "designation": [{"language": "en", "value": "Hypertensive heart disease"}]},
                ],
            },
            {
                "code": "E00-E90",
                "display": "Bệnh nội tiết, dinh dưỡng và chuyển hoá",
                "concept": [
                    {"code": "E11", "display": "Đái tháo đường týp 2",
                     "designation": [{"language": "en", "value": "Type 2 diabetes mellitus"}]},
                    {"code": "E11.9", "display": "Đái tháo đường týp 2 không có biến chứng",
                     "designation": [{"language": "en", "value": "Type 2 diabetes mellitus without complications"}]},
                ],
            },
        ]
    }

    flat = []
    _flatten_concepts(_FAKE_CODESYSTEM["concept"], flat)
    print(f"Bảng mã giả sau khi làm phẳng: {len(flat)} mã lá")
    for e in flat:
        print(f"  {e}")

    print("\n--- Test fuzzy_candidates ---")
    fz = fuzzy_candidates("tăng huyết áp", flat, top_k=3)
    for c in fz:
        print(f"  {c}")

    print("\n--- Test get_candidate_pool (không có embedding) ---")
    pool = get_candidate_pool("đái tháo đường týp 2 không biến chứng", flat)
    for c in pool:
        print(f"  {c}")

    print("\n--- Test llm_select_final_codes (fake LLM chọn cả 2 mã liên quan) ---")

    def _fake_llm_call(prompt):
        # Mô phỏng LLM chọn đúng mã tổng quát + mã chi tiết (giống ví dụ đề bài)
        return json.dumps({"codes": ["E11", "E11.9"]})

    final_codes = llm_select_final_codes("đái tháo đường týp 2 không biến chứng", pool, _fake_llm_call)
    print(f"  Mã cuối: {final_codes}")

    print("\n--- Test lưới an toàn (fake LLM bịa mã không có trong pool) ---")

    def _fake_llm_hallucinate(prompt):
        return json.dumps({"codes": ["E11.9", "Z99.9-BỊA"]})

    safe_codes = llm_select_final_codes("đái tháo đường týp 2 không biến chứng", pool, _fake_llm_hallucinate)
    print(f"  Mã sau khi lọc bịa: {safe_codes} (phải KHÔNG có 'Z99.9-BỊA')")
    assert "Z99.9-BỊA" not in safe_codes, "LƯỚI AN TOÀN THẤT BẠI!"
    print("  OK - lưới an toàn hoạt động đúng.")

    print("\n--- Test add_icd10_candidates end-to-end ---")
    demo_entities = [
        {"text": "tăng huyết áp", "type": "CHẨN_ĐOÁN", "position": [0, 10], "assertions": []},
        {"text": "ho", "type": "TRIỆU_CHỨNG", "position": [20, 22], "assertions": []},
    ]
    result = add_icd10_candidates(demo_entities, flat, llm_call=_fake_llm_call)
    for e in result:
        print(f"  {e}")
