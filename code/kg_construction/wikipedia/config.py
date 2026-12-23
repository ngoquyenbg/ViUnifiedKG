"""Paths and settings of the Wikipedia collection (dump location, medical category keywords, batch size)."""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
from pathlib import Path

BASE_DIR = Path(PROJECT_ROOT, 'ViMedKGWiki')
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
FILTERED_DIR = DATA_DIR / "filtered"
PARSED_DIR = DATA_DIR / "parsed"
TRIPLES_DIR = DATA_DIR / "triples"
GRAPH_DIR = DATA_DIR / "graph"
LABEL_STUDIO_DIR = BASE_DIR / "label_studio"

WIKI_DUMP_URL = "https://dumps.wikimedia.org/viwiki/latest/viwiki-latest-pages-articles.xml.bz2"
WIKI_DUMP_FILE = RAW_DIR / "viwiki-latest-pages-articles.xml.bz2"

MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct"

MEDICAL_CATEGORIES = [
    "bệnh", "y học", "dược phẩm", "thuốc",
    "vi khuẩn", "virus", "bệnh truyền nhiễm",
    "ung thư", "giải phẫu học", "triệu chứng",
    "bệnh học", "y tế", "sinh lý học",
    "bệnh di truyền", "miễn dịch học",
    "nội tiết", "thần kinh học", "tim mạch",
    "hô hấp", "tiêu hóa",
    "dược",
    "vi sinh",
    "ký sinh",
    "vắc",
    "xét nghiệm",
    "phẫu thuật",
    "chẩn đoán",
]

ENTITY_TYPES = [
    "Disease", "Finding", "Drug", "DiagnosticTest",
    "TherapeuticProcedure", "Anatomy", "Pathogen",
]

RELATION_TYPES = [
    "caused_by", "has_finding", "affects",
    "treated_by_drug", "treated_by_procedure",
    "diagnosed_by", "alleviates",
    "is_a", "part_of", "associated_with",
]

RELATION_SCHEMA = {
    "caused_by":            {"subject": ["Disease"],                   "object": ["Pathogen", "Disease"]},
    "has_finding":          {"subject": ["Disease"],                   "object": ["Finding"]},
    "affects":              {"subject": ["Disease", "Pathogen"],       "object": ["Anatomy"]},
    "treated_by_drug":      {"subject": ["Disease", "Finding"],        "object": ["Drug"]},
    "treated_by_procedure": {"subject": ["Disease", "Finding"],        "object": ["TherapeuticProcedure"]},
    "diagnosed_by":         {"subject": ["Disease"],                   "object": ["DiagnosticTest", "Finding"]},
    "alleviates":           {"subject": ["Drug"],                      "object": ["Finding"]},
    "is_a":                 {"subject": ["Disease", "Anatomy"],        "object": ["Disease", "Anatomy"]},
    "part_of":              {"subject": ["Anatomy"],                   "object": ["Anatomy"]},
    "associated_with":      {"subject": ["Disease", "Drug", "Finding"],"object": ["Disease", "Drug", "Finding", "Anatomy"]},
}

SECTION_RELATION_HINTS = {
    "nguyên nhân": ["caused_by"],
    "căn nguyên":  ["caused_by"],
    "triệu chứng": ["has_finding"],
    "dấu hiệu":    ["has_finding", "diagnosed_by"],
    "chẩn đoán":   ["diagnosed_by"],
    "xét nghiệm":  ["diagnosed_by"],
    "điều trị":    ["treated_by_drug", "treated_by_procedure"],
    "thuốc":       ["treated_by_drug", "alleviates"],
    "phẫu thuật":  ["treated_by_procedure"],
    "biến chứng":  ["associated_with"],
    "dịch tễ":     ["associated_with"],
    "bệnh lý":     ["is_a", "associated_with"],
}

INFOBOX_FIELD_MAP = {
    "symptoms":       ("has_finding",          "Finding"),
    "signs":          ("has_finding",          "Finding"),
    "complications":  ("associated_with",      "Disease"),
    "causes":         ("caused_by",            "Pathogen"),
    "risks":          ("associated_with",      "Disease"),
    "treatments":     ("treated_by_drug",      "Drug"),
    "medication":     ("treated_by_drug",      "Drug"),
    "surgery":        ("treated_by_procedure", "TherapeuticProcedure"),
    "procedures":     ("treated_by_procedure", "TherapeuticProcedure"),
    "diagnosis":      ("diagnosed_by",         "DiagnosticTest"),
    "differential":   ("associated_with",      "Disease"),
}

BATCH_SIZE = 400
STUB_MIN_CHARS = 200

SKIP_SECTION_KEYWORDS = [
    "tham khảo", "liên kết ngoài", "xem thêm", "ghi chú", "chú thích",
    "thư mục", "đọc thêm", "nguồn", "ghi chép", "chú giải",
    "thời cổ", "thời trung", "sơ kỳ", "hậu kỳ", "cận đại",
    "lịch sử", "niên đại", "ngoại sử",
    "giải phẫu cá", "giải phẫu lưỡng", "giải phẫu bò sát",
    "giải phẫu chim", "giải phẫu thú", "giải phẫu động vật không",
]
MAX_TOKENS_PER_CHUNK = 1500
CHUNK_OVERLAP_CHARS = 200
LLM_MAX_RETRY = 2
LLM_TEMPERATURE = 0.1
LLM_MAX_NEW_TOKENS = 512
LLM_SECTION_BATCH_SIZE = 6
INFOBOX_CONFIDENCE = 0.90
LLM_CONFIDENCE = 0.75
