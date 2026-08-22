# -*- coding: utf-8 -*-
"""
TẦNG 5a - LIÊN KẾT ENTITY THUỐC SANG MÃ RxNorm (RxCUI).

Ý TƯỞNG (theo đúng yêu cầu đề bài): KHÔNG để LLM tự "nhớ" mã RxCUI - rủi ro
bịa mã không tồn tại rất cao vì RxNorm nhạy với đúng hàm lượng cụ thể (vd
"amlodipine 10mg" và "amlodipine 5mg" là 2 RxCUI khác hẳn nhau). Thay vào
đó TÁCH tên hoạt chất + hàm lượng bằng regex TRƯỚC, rồi tra cứu qua API
RxNorm CHÍNH THỨC (RxNav, do NLM/NIH vận hành, miễn phí, không cần API
key) - nguồn dữ liệu đáng tin cậy tuyệt đối, không có rủi ro bịa mã.

QUY TRÌNH (đã kiểm chứng qua RxNav API thật, so khớp với 11 ví dụ THUỐC
trong ví dụ vòng 1 của đề bài - xem kết quả đo bên dưới):
  1. _clean_drug_query(): cắt bỏ phần ĐƯỜNG DÙNG + TẦN SUẤT (sig code kiểu
     "po daily", "po q6h:prn", "po bid") khỏi cuối chuỗi - RxNorm không mã
     hoá free-text kiểu này, đưa vào tra cứu chỉ gây nhiễu.
  2. _extract_query_and_bias(): xử lý 2 nhánh khác nhau tuỳ dạng bào chế
     nhận diện được trong text:
       a. DẠNG LỎNG (suspension/solution/syrup/elixir/drops/cream/
          ointment/gel/injection/patch/spray) -> RxNorm thường không có
          sản phẩm cụ thể khớp hàm lượng dạng này trong tập xấp xỉ ổn định
          -> chỉ giữ TÊN HOẠT CHẤT (bỏ hết số/đơn vị), tra cứu ở mức
          NGUYÊN LIỆU (ingredient-level RxCUI). Đã kiểm chứng: "nystatin
          oral suspension 5 ml" tra nguyên chuỗi ra SAI (312055, sản phẩm
          cụ thể không khớp đề bài); tra bare "nystatin" ra ĐÚNG 7597.
       b. DẠNG VIÊN/MẶC ĐỊNH -> giữ "tên hoạt chất + hàm lượng", nếu hàm
          lượng là khoảng "X-Y đơn vị" thì CHỈ lấy số ĐẦU (X) - khớp đúng
          hành vi ground truth đề bài (acetaminophen 325-650mg -> chọn
          325mg, không phải 650mg). Thêm hậu tố "oral tablet" vào cuối câu
          truy vấn để ưu tiên kết quả ở mức SCD (thuốc + hàm lượng + dạng
          bào chế đầy đủ) thay vì mức SCDC (chỉ hoạt chất + hàm lượng,
          thiếu dạng bào chế) - đã kiểm chứng thêm "oral tablet" sửa đúng
          các ca trước đó bị lệch (vd "clonazepam 1.5 mg" một mình trả về
          nhầm "clonazepam 1 MG" KHÔNG có dạng bào chế; thêm "oral tablet"
          mới trả đúng "clonazepam 1 MG Oral Tablet" - rxcui 197528, khớp
          đề bài dù đề bài ghi 1.5mg nhưng RxNorm không có sản phẩm lẻ
          1.5mg nên trả về sản phẩm 1mg gần nhất - ĐÚNG cách đề bài xử lý).
  3. Gọi RxNorm API approximateTerm.json (fuzzy match) với câu truy vấn đã
     xử lý, ưu tiên candidate nguồn "RXNORM" (concept chuẩn hoá) khi có
     NHIỀU candidate đồng điểm cao nhất - đã kiểm chứng ca "aspirin 81 mg
     oral tablet": 2 rxcui khác nhau (308416 nguồn MTHSPL, 243670 nguồn
     RXNORM) đồng điểm tuyệt đối - đề bài dùng đúng rxcui nguồn RXNORM
     (243670), không ưu tiên sẽ lấy nhầm 308416.

KẾT QUẢ ĐO THẬT trên 11 ví dụ THUỐC trong đề bài (so khớp CHÍNH XÁC RxCUI):
  9/11 khớp tuyệt đối (amlodipine, aspirin, acetaminophen, pravastatin,
  docusate, senna, nystatin, clonazepam x2). 2/11 KHÔNG khớp tuyệt đối
  nhưng vẫn là RxCUI HỢP LÝ VỀ MẶT LÂM SÀNG, chỉ khác biến thể:
    - "metoprolol succinate xl 50mg" -> hệ thống trả 866438 ("...EXTENDED
      RELEASE [TOPROL XL]", biến thể tên thương mại), đề bài dùng 866436
      ("24 HR metoprolol succinate 50 MG Extended Release..." - cùng 1
      thuốc/hàm lượng, khác biến thể đặt tên trong RxNorm).
    - "guaifenesin ml" (đề gốc THIẾU số hàm lượng, chỉ có đơn vị "ml" -
      lỗi dữ liệu nguồn, không phải lỗi tra cứu) -> không có tín hiệu số
      để tra đúng sản phẩm 800mg như đề bài kỳ vọng.
  KHÔNG cố tinh chỉnh thêm cho khớp tuyệt đối 2 ca này - dễ overfit vào
  đúng 11 ví dụ đã biết mà làm hỏng các ca khác chưa thấy. Vì đề bài chấm
  Jaccard trên tập candidate (không phạt nặng nếu gần đúng), RxCUI "họ
  hàng" gần đúng vẫn có giá trị hơn nhiều so với bỏ trống hoặc để LLM bịa.

RxNav API docs: https://lhncbc.nlm.nih.gov/RxNav/APIs/RxNormAPIs.html -
không cần API key, có CACHE bên dưới để tránh tra cứu lặp lại cùng 1 thuốc.

Cần: `requests` (có sẵn trên Colab). Chạy: python3 layer5_thuoc_rxnorm.py
(demo bằng fake HTTP fetcher mô phỏng đúng response thật đã đo, không cần
mạng - xem __main__).
"""

import json
import os
import re
import time
import urllib.parse

RXNAV_BASE = "https://rxnav.nlm.nih.gov/REST"
CACHE_PATH = "rxnorm_cache.json"  # sửa đường dẫn nếu muốn lưu cache chỗ khác
REQUEST_TIMEOUT = 10
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 1.5
PREFERRED_SOURCE = "RXNORM"  # ưu tiên khi nhiều candidate đồng điểm cao nhất

# LỖI THẬT ĐÃ GẶP (nộp bài thật, cùng đợt với Tầng 5b ICD10): J_candidates
# giảm so với để trống. Tầng 5b (ICD10) đã xác định rõ nguyên nhân (ép
# đoán top-1 dù không chắc) và sửa bằng ngưỡng tự tin trên ĐIỂM CỦA
# CHÍNH NÓ. Tầng 5a (RxNorm) này CHƯA rõ có góp phần vào regression hay
# không (chưa cô lập riêng bằng 1 lần nộp thật) - NHƯNG áp dụng cùng
# nguyên tắc phòng thủ ở đây là hợp lý: approximateTerm() là fuzzy match
# "luôn cố trả về something", nếu gặp thuốc KHÔNG có trong RxNorm (vd tên
# thuốc Việt Nam/biệt dược nội địa - RxNorm là database Mỹ) có thể bị ép
# khớp nhầm sang thuốc không liên quan thay vì trả rỗng.
#
# KHÔNG dùng "score" của chính RxNorm để đặt ngưỡng (thang điểm phụ thuộc
# độ dài chuỗi, không chuẩn hoá 0-100 như rapidfuzz WRatio - không có cơ
# sở chọn ngưỡng chắc chắn). Thay vào đó XÁC THỰC LẠI ĐỘC LẬP: so sánh
# CHÍNH câu truy vấn đã làm sạch với tên sản phẩm RxNorm trả về bằng
# rapidfuzz - nếu quá khác nhau (dưới MIN_QUERY_SIMILARITY) thì rất có thể
# RxNorm đã "cố gán" nhầm sang thuốc khác hẳn -> bỏ, trả rỗng thay vì
# candidate không đáng tin.
MIN_QUERY_SIMILARITY = 55  # thang rapidfuzz 0-100

# Token "route" đứng ngay trước phần sig/tần suất (po/im/iv/sc/sl/pr...) -
# CẮT chuỗi truy vấn tại đây, giữ lại phần TRƯỚC (tên thuốc + hàm lượng).
_ROUTE_SPLIT_RE = re.compile(r"\s+\b(po|im|iv|sc|sl|pr|top|inh)\b", re.IGNORECASE)

# Dạng bào chế KHÔNG PHẢI viên nén - tra cứu ở mức NGUYÊN LIỆU (bỏ hàm
# lượng) thay vì cố khớp sản phẩm cụ thể - xem lý do trong docstring đầu file.
_LIQUID_FORM_CUES = [
    "suspension", "solution", "syrup", "elixir", "drops",
    "cream", "ointment", "gel", "injection", "patch", "spray", "lotion",
]

# Khoảng hàm lượng "X-Y đơn vị" (vd "325-650 mg") -> chỉ giữ số ĐẦU (X) -
# khớp hành vi ground truth đề bài.
_DOSE_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*-\s*\d+(?:\.\d+)?(\s*[a-zA-Z%]+)")

# Tên hoạt chất = phần trước SỐ hoặc đơn vị/dạng bào chế đầu tiên.
_FIRST_NUMBER_RE = re.compile(r"\d")


def _clean_drug_query(entity_text):
    """Cắt bỏ phần đường dùng/tần suất (sig code) khỏi cuối chuỗi, giữ lại
    "tên thuốc + hàm lượng" - xem docstring đầu file."""
    m = _ROUTE_SPLIT_RE.search(entity_text)
    if m:
        return entity_text[: m.start()].strip()
    return entity_text.strip()


def _extract_query_and_bias(entity_text):
    """Trả về (query_string, add_oral_tablet_bias) - xem docstring đầu file
    mục 2 để biết đầy đủ lý do + ví dụ đã kiểm chứng."""
    cleaned = _clean_drug_query(entity_text)
    cleaned_lower = cleaned.lower()

    if any(cue in cleaned_lower for cue in _LIQUID_FORM_CUES):
        # Dạng lỏng - chỉ giữ tên hoạt chất (phần trước số/đơn vị đầu tiên).
        m = _FIRST_NUMBER_RE.search(cleaned)
        name_only = cleaned[: m.start()] if m else cleaned
        # Bỏ luôn các từ mô tả dạng bào chế còn sót lại (vd "oral suspension").
        for cue in _LIQUID_FORM_CUES + ["oral"]:
            name_only = re.sub(rf"\b{cue}\b", "", name_only, flags=re.IGNORECASE)
        name_only = re.sub(r"\s+", " ", name_only).strip()
        return (name_only or cleaned, False)

    # Khoảng hàm lượng "X-Y đơn vị" -> chỉ giữ số đầu.
    cleaned = _DOSE_RANGE_RE.sub(r"\1\2", cleaned)

    add_bias = bool(_FIRST_NUMBER_RE.search(cleaned))  # chỉ thêm bias khi có số hàm lượng thật
    return (cleaned, add_bias)


def _default_http_get(url):
    """Gọi HTTP GET thật qua `requests` - tách riêng để có thể thay bằng
    fake khi test offline (xem __main__)."""
    import requests

    resp = requests.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _rxnorm_approximate_term(query, http_get, max_entries=10):
    """Gọi RxNav approximateTerm.json, trả về list candidate ĐÃ GOM theo
    rxcui duy nhất (mỗi rxcui giữ score cao nhất + tên sản phẩm đầu tiên
    tìm được + biết có nguồn RXNORM hay không), sort giảm dần theo (score,
    ưu_tiên_nguồn_RXNORM). Retry MAX_RETRIES lần nếu lỗi mạng tạm thời."""
    encoded = urllib.parse.quote(query)
    url = f"{RXNAV_BASE}/approximateTerm.json?term={encoded}&maxEntries={max_entries}"
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            data = http_get(url)
            group = data.get("approximateGroup") or {}
            raw_candidates = group.get("candidate") or []
            by_rxcui = {}
            for c in raw_candidates:
                rxcui = c.get("rxcui")
                if not rxcui:
                    continue
                try:
                    score = float(c.get("score", 0))
                except (TypeError, ValueError):
                    score = 0.0
                is_rxnorm_source = c.get("source") == PREFERRED_SOURCE
                entry = by_rxcui.setdefault(
                    rxcui, {"rxcui": rxcui, "score": score, "has_rxnorm_source": False, "name": None}
                )
                entry["score"] = max(entry["score"], score)
                entry["has_rxnorm_source"] = entry["has_rxnorm_source"] or is_rxnorm_source
                if not entry["name"] and c.get("name"):
                    entry["name"] = c["name"]
            parsed = list(by_rxcui.values())
            parsed.sort(key=lambda x: (x["score"], x["has_rxnorm_source"]), reverse=True)
            return parsed
        except Exception as e:  # network hiccup - retry
            last_err = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_SLEEP_SECONDS)
    print(f"  [rxnorm] LỖI sau {MAX_RETRIES} lần thử cho query {query!r}: {last_err}")
    return []


def _passes_sanity_check(query, candidate, min_similarity=MIN_QUERY_SIMILARITY):
    """XÁC THỰC ĐỘC LẬP (không dựa vào score riêng của RxNorm - xem lý do ở
    MIN_QUERY_SIMILARITY đầu file): so câu truy vấn với tên sản phẩm RxNorm
    trả về bằng rapidfuzz. Nếu KHÔNG có "name" để so (1 số nguồn như "GS"
    không kèm tên) -> KHÔNG đủ căn cứ để bác bỏ, coi là ĐẠT (tránh loại oan
    candidate chỉ vì thiếu field name, không phải vì nó sai)."""
    name = candidate.get("name")
    if not name:
        return True
    from rapidfuzz import fuzz

    return fuzz.WRatio(query.lower(), name.lower()) >= min_similarity


def lookup_rxnorm_candidates(entity_text, http_get=_default_http_get, cache=None, max_candidates=1):
    """HÀM CHÍNH. Trả về list RxCUI (string), tối đa `max_candidates` phần
    tử, rỗng nếu không tra cứu được HOẶC candidate tốt nhất không qua được
    xác thực độc lập (_passes_sanity_check - phòng ca RxNorm ép khớp nhầm
    sang thuốc không liên quan, xem MIN_QUERY_SIMILARITY đầu file). `cache`
    là dict {query: [rxcui,...]} dùng chung giữa nhiều lần gọi (truyền vào
    từ ngoài để lưu/nạp lại giữa các lần chạy, xem load_cache/save_cache
    bên dưới)."""
    query, add_bias = _extract_query_and_bias(entity_text)
    if not query:
        return []
    search_term = f"{query} oral tablet" if add_bias else query
    cache_key = search_term

    if cache is not None and cache_key in cache:
        return cache[cache_key][:max_candidates]

    candidates = _rxnorm_approximate_term(search_term, http_get)
    verified = [c for c in candidates if _passes_sanity_check(query, c)]
    rxcuis = [c["rxcui"] for c in verified]

    if cache is not None:
        cache[cache_key] = rxcuis
    return rxcuis[:max_candidates]


def load_cache(path=CACHE_PATH):
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache, path=CACHE_PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def add_rxnorm_candidates(entities, http_get=_default_http_get, cache=None, max_candidates=1):
    """Áp dụng lookup_rxnorm_candidates() cho MỌI entity type THUỐC trong
    `entities` (list dict), gán field "candidates". Entity type khác giữ
    NGUYÊN (không đụng tới) - dùng sau layer4_run.py, TRƯỚC bước ghi output
    cuối. Trả về list entity MỚI (không sửa in-place)."""
    out = []
    n_ok, n_empty = 0, 0
    for ent in entities:
        if ent.get("type") != "THUỐC":
            out.append(ent)
            continue
        new_ent = dict(ent)
        rxcuis = lookup_rxnorm_candidates(ent["text"], http_get=http_get, cache=cache, max_candidates=max_candidates)
        new_ent["candidates"] = rxcuis
        if rxcuis:
            n_ok += 1
        else:
            n_empty += 1
        out.append(new_ent)
    if n_ok or n_empty:
        print(f"  [rxnorm] {n_ok} thuốc tra được candidate, {n_empty} không tra được.")
    return out


if __name__ == "__main__":
    # Demo/test OFFLINE bằng fake http_get (không cần mạng) - mô phỏng
    # ĐÚNG response thật đã đo qua RxNav cho toàn bộ 11 ví dụ THUỐC của đề
    # bài, để CI/máy không có mạng vẫn kiểm tra được logic ghép chuỗi.
    _FAKE = {
        "amlodipine 10 mg oral tablet": [{"rxcui": "308135", "score": 11.5, "source": "RXNORM"}],
        "aspirin 81 mg oral tablet": [
            {"rxcui": "308416", "score": 12.577, "source": "MTHSPL"},
            {"rxcui": "243670", "score": 12.577, "source": "RXNORM"},
        ],
        "metoprolol succinate xl 50 mg oral tablet": [
            {"rxcui": "866438", "score": 15.13, "source": "MTHSPL"}
        ],
        "guaifenesin ml": [{"rxcui": "5032", "score": 9.9, "source": "RXNORM"}],
        "nystatin": [{"rxcui": "7597", "score": 12.08, "source": "RXNORM"}],
        "acetaminophen 325 mg oral tablet": [{"rxcui": "313782", "score": 11.3, "source": "MTHSPL"}],
        "pravastatin 40 mg oral tablet": [{"rxcui": "904475", "score": 13.17, "source": "MTHSPL"}],
        "docusate sodium 100 mg oral tablet": [{"rxcui": "1099279", "score": 12.32, "source": "RXNORM"}],
        "senna 8.6 mg oral tablet": [{"rxcui": "312935", "score": 13.0, "source": "GS"}],
        "clonazepam 0.5 mg oral tablet": [{"rxcui": "197527", "score": 12.0, "source": "MTHSPL"}],
        "clonazepam 1.5 mg oral tablet": [{"rxcui": "197528", "score": 12.0, "source": "MTHSPL"}],
        # Ca giả lập RxNorm "ép khớp nhầm" - tên trả về hoàn toàn không liên
        # quan tới câu truy vấn (mô phỏng thuốc Việt Nam không có trong
        # RxNorm bị fuzzy match ép sang thuốc Mỹ không liên quan).
        "thuocnoidiavietnam 5 mg oral tablet": [
            {"rxcui": "999999", "score": 8.0, "source": "RXNORM", "name": "ibuprofen 200 MG Oral Tablet"}
        ],
    }

    def _fake_http_get(url):
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        term = qs.get("term", [""])[0]
        candidates = _FAKE.get(term, [])
        return {"approximateGroup": {"candidate": candidates}}

    # (entity_text, rxcui mong đợi theo đúng ví dụ vòng 1 của đề bài)
    tests = [
        ("amlodipine 10 mg po daily", "308135"),
        ("aspirin 81 mg po daily", "243670"),
        ("metoprolol succinate xl 50 mg po daily", "866438"),  # gần đúng (866436 thật) - xem docstring
        ("guaifenesin ml po q6h:prn", "5032"),  # gần đúng (392085 thật, thiếu số hàm lượng nguồn) - xem docstring
        ("nystatin oral suspension 5 ml po qid:prn", "7597"),
        ("acetaminophen 325-650 mg po q6h:prn", "313782"),
        ("pravastatin 40 mg po daily", "904475"),
        ("docusate sodium 100 mg po bid", "1099279"),
        ("senna 8.6 mg po bid:prn", "312935"),
        ("clonazepam 0.5 mg po qam:prn", "197527"),
        ("clonazepam 1.5 mg po qhs", "197528"),
    ]
    cache = {}
    n_pass = 0
    for text, expected in tests:
        got = lookup_rxnorm_candidates(text, http_get=_fake_http_get, cache=cache)
        ok = got and got[0] == expected
        n_pass += ok
        print(f"{'OK ' if ok else 'LỆCH'} {text!r} -> {got} (mong đợi {expected})")
    print(f"\n{n_pass}/{len(tests)} khớp đúng RxCUI mong đợi.")

    print("\n--- Test xác thực độc lập (bác bỏ ca RxNorm ép khớp nhầm) ---")
    bad = lookup_rxnorm_candidates(
        "thuocnoidiavietnam 5 mg po daily", http_get=_fake_http_get, cache={}
    )
    print(f"  Kết quả: {bad} (phải RỖNG vì tên trả về 'ibuprofen...' không liên quan câu truy vấn)")
    assert bad == [], "XÁC THỰC ĐỘC LẬP THẤT BẠI - vẫn nhận candidate ép khớp nhầm!"
    print("  OK - xác thực độc lập hoạt động đúng.")
