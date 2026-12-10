import os
import re
import sqlite3
import time
from typing import Any, List, Optional, Tuple
from deep_translator import GoogleTranslator

# Bắt đầy đủ các dạng bao công thức LaTeX: $$, $, \(, \[, và \begin{env}...\end{env}
LATEX_PATTERN = re.compile(
    r'\$\$[\s\S]+?\$\$|\$[^$]+?\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\]|\\begin\{([a-zA-Z0-9*]+)\}[\s\S]+?\\end\{\1\}'
)

# Bắt lại placeholder VARi (ưu tiên mới), MATHTOKENiX, hoặc __MATH_i__ (tương thích ngược)
PLACEHOLDER_RESTORE_PATTERN = re.compile(
    r'\bVAR\s*(\d+)\b|MATHTOKEN(\d+)X|__\s*MATH_\s*(\d+)\s*__', flags=re.IGNORECASE
)
_ANY_PLACEHOLDER_RE = re.compile(
    r'\bVAR\s*\d+\b|MATHTOKEN\d+X|__\s*MATH_\s*\d+\s*__', flags=re.IGNORECASE
)

# 1. Bảng bung từ viết tắt toán học và mẫu lọc khẩu ngữ
VI_SHORTHAND_MAP = {
    r'\bgtnn\b': 'giá trị nhỏ nhất',
    r'\bgtln\b': 'giá trị lớn nhất',
    r'\bbđt\b': 'bất đẳng thức',
    r'\bbpt\b': 'bất phương trình',
    r'\bhpt\b': 'hệ phương trình',
    r'\bptbh\b': 'phương trình bậc hai',
    r'\bptlg\b': 'phương trình lượng giác',
    r'\bpt\b': 'phương trình',
    r'\bcmr\b': 'chứng minh rằng',
    r'\bc/m\b': 'chứng minh',
    r'\btx[đd]\b': 'tập xác định',
    r'\bđkxđ\b': 'điều kiện xác định',
    r'\bdkxd\b': 'điều kiện xác định',
    r'\bđk\b': 'điều kiện',
    r'\btc[đd]\b': 'tiệm cận đứng',
    r'\btcn\b': 'tiệm cận ngang',
    r'\btcx\b': 'tiệm cận xiên',
    r'\bcđ\b': 'cực đại',
    r'\bct\b': 'cực tiểu',
    r'\bucln\b': 'ước chung lớn nhất',
    r'\bbcnn\b': 'bội chung nhỏ nhất',
    r'\bntcn\b': 'nguyên tố cùng nhau',
    r'\bcsc\b': 'cấp số cộng',
    r'\bcsn\b': 'cấp số nhân',
    r'\bvt\b': 'vế trái',
    r'\bvp\b': 'vế phải',
    r'\bđpcm\b': 'điều phải chứng minh',
}

NOISE_PREFIX_PATTERN = re.compile(
    r'^(?:mọi người ơi|các bạn ơi|cho mình hỏi|cho em hỏi|giúp mình|giúp em|'
    r'ai giải giúp|làm ơn|hãy giúp|bài toán này làm sao|đề bài là)\s*[,:;.-]*\s*',
    flags=re.IGNORECASE,
)

VI_ACCENT_CHARS = r'[àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]'

# 2. Bảng khử đa nghĩa tiếng Việt trước khi dịch
VI_DISAMBIGUATION = [
    (r'\btrên\s+đoạn\b', 'trên khoảng đóng'),
    (r'\btrên\s+nửa\s+khoảng\b', 'trên khoảng nửa đóng'),
    (r'\btập\s+xác\s+định\b', 'tap_xac_dinh'),
    (r'\bđiều\s+kiện\s+xác\s+định\b', 'dieu_kien_xac_dinh'),
    (r'\btiệm\s+cận\s+đứng\b', 'tiem_can_dung'),
    (r'\btiệm\s+cận\s+ngang\b', 'tiem_can_ngang'),
    (r'\btiệm\s+cận\s+xiên\b', 'tiem_can_xien'),
    (r'\bđiểm\s+cực\s+đại\b', 'diem_cuc_dai'),
    (r'\bđiểm\s+cực\s+tiểu\b', 'diem_cuc_tieu'),
    (r'\bđiểm\s+cực\s+trị\b', 'diem_cuc_tri'),
    (r'\bcực\s+đại\b', 'cuc_dai'),
    (r'\bcực\s+tiểu\b', 'cuc_tieu'),
    (r'\bcực\s+trị\b', 'cuc_tri'),
    (r'\bcó\s+nghiệm\s+kép\b', 'co_nghiem_kep'),
    (r'\bnghiệm\s+kép\b', 'nghiem_kep'),
    (r'\bnghiệm\s+nguyên\s+dương\b', 'nghiem_nguyen_duong'),
    (r'\bnghiệm\s+nguyên\b', 'nghiem_nguyen'),
    (r'\bnghiệm\s+thực\s+phân\s+biệt\b', 'nghiem_thuc_phan_biet'),
    (r'\bnghiệm\s+phân\s+biệt\b', 'nghiem_phan_biet'),
    (r'\bnghiệm\s+thực\b', 'nghiem_thuc'),
    (r'\bnghiệm\s+dương\b', 'nghiem_duong'),
    (r'\bnghiệm\s+duy\s+nhất\b', 'nghiem_duy_nhat'),
    (r'\bvô\s+nghiệm\b', 'vo_nghiem'),
    (r'\bcó\s+nghiệm\b', 'co_nghiem'),
    (r'\bnghiệm\s+(?:bậc\s*2|bậc\s+hai)\b', 'nghiem_bac_2'),
    (r'\bnghiệm\b', 'nghiem_so'),
    (r'\bphương\s+trình\s+bậc\s*(?:2|hai)\b', 'phuong_trinh_bac_2'),
    (r'\bbậc\s*(?:2|hai)\b', 'bac_2'),
    (r'\bbậc\s*(?:3|ba)\b', 'bac_3'),
    (r'\bđồng\s+biến\b', 'tăng đơn điệu'),
    (r'\bnghịch\s+biến\b', 'giảm đơn điệu'),
    (r'\bnguyên\s+hàm\b', 'tích phân bất định'),
    (r'\btiếp\s+tuyến\b', 'đường tiếp tuyến'),
    (r'\bước\s+chung\s+lớn\s+nhất\b', 'ucln_token'),
    (r'\bbội\s+chung\s+nhỏ\s+nhất\b', 'bcnn_token'),
    (r'\btích\s+vô\s+hướng\b', 'tich_vo_huong'),
    (r'\btích\s+có\s+hướng\b', 'tich_co_huong'),
    (r'\bgiá\s+trị\s+riêng\b', 'gia_tri_rieng'),
    (r'\b(?:véc-tơ|vectơ|vector)\s+riêng\b', 'vector_rieng'),
    (r'\bma\s+trận\s+nghịch\s+đảo\b', 'ma_tran_nghich_dao'),
    (r'\bhạng\s+của\s+ma\s+trận\b', 'hang_ma_tran'),
    (r'\bsố\s+chính\s+phương\b', 'so_chinh_phuong'),
    (r'\bsố\s+nguyên\s+tố\b', 'so_nguyen_to'),
    (r'\bnguyên\s+tố\s+cùng\s+nhau\b', 'nguyen_to_cung_nhau'),
]

# 2. Bảng hậu chuẩn hóa tiếng Anh sau dịch (ép về chuẩn ngữ liệu MathBERT)
POST_EN_RULES = [
    # Đổi For/Give/Let/Suppose ở đầu câu về Given
    (r'^(?:For|Give|Let|Suppose)\s+(?=VAR\d+|MATHTOKEN\d+X|__MATH_\d+__|positive\b|real\b|integer\b|all\b|the\b|a\b|an\b)', 'Given '),
    (r'^Given\s+that\s+(?=VAR\d+|MATHTOKEN\d+X|__MATH_\d+__)', 'Given '),
    (r'\bGiven\s+function\b', 'Given the function'),
    (r'\bGiven\s+pyramid\b', 'Given pyramid'),
    (r'\blateral\s+edge\b', 'Lateral edge'),
    (r'\bthat\s+when\b', 'that when'),
    # Đổi smallest/largest value -> minimum/maximum value
    (r'\b(?:smallest|lowest|least)\s+value\b', 'minimum value'),
    (r'\b(?:largest|greatest|highest|biggest)\s+value\b', 'maximum value'),
    # Đổi động từ tính toán về đúng chuẩn học thuật
    (r'\b(?:Calculate|Compute|Count|Find)\s+(?:the\s+)?integral\b', 'Evaluate the integral'),
    (r'\b(?:Calculate|Compute|Count|Evaluate)\s+(?:the\s+)?limit\b', 'Find the limit'),
    (r'\b(?:Compute|Count|Evaluate)\s+(?:the\s+)?derivative\b', 'Calculate the derivative'),
    # Chuẩn hóa giới từ và khoảng/đoạn
    (r'\bon\s+(?:the\s+)?(?:closed\s+interval|half-open\s+interval|segment|paragraph|stage|period|section|range)\b', 'on the interval'),
    (r'\bdivisible\s+for\b', 'divisible by'),
    # Khôi phục các token khử đa nghĩa sang tiếng Anh chuẩn
    (r'\btap_xac_dinh\b', 'domain'),
    (r'\bdieu_kien_xac_dinh\b', 'existence condition'),
    (r'\btiem_can_dung\b', 'vertical asymptote'),
    (r'\btiem_can_ngang\b', 'horizontal asymptote'),
    (r'\btiem_can_xien\b', 'oblique asymptote'),
    (r'\bdiem_cuc_dai\b', 'local maximum point'),
    (r'\bdiem_cuc_tieu\b', 'local minimum point'),
    (r'\bdiem_cuc_tri\b', 'critical point'),
    (r'\bcuc_dai\b', 'local maximum'),
    (r'\bcuc_tieu\b', 'local minimum'),
    (r'\bcuc_tri\b', 'extrema'),
    (r'\bco_nghiem_kep\b', 'has a double root'),
    (r'\bnghiem_kep\b', 'double root'),
    (r'\bnghiem_nguyen_duong\b', 'positive integer roots'),
    (r'\bnghiem_nguyen\b', 'integer roots'),
    (r'\bnghiem_thuc_phan_biet\b', 'distinct real roots'),
    (r'\bnghiem_phan_biet\b', 'distinct roots'),
    (r'\bnghiem_thuc\b', 'real roots'),
    (r'\bnghiem_duong\b', 'positive roots'),
    (r'\bnghiem_duy_nhat\b', 'unique root'),
    (r'\bvo_nghiem\b', 'no solution'),
    (r'\bco_nghiem\b', 'has roots'),
    (r'\bnghiem_bac_2\b', 'quadratic roots'),
    (r'\bnghiem_so\b', 'roots'),
    (r'\bphuong_trinh_bac_2\b', 'quadratic equation'),
    (r'\bbac_2\b', 'quadratic'),
    (r'\bbac_3\b', 'cubic'),
    (r'\bucln_token\b', 'greatest common divisor'),
    (r'\bbcnn_token\b', 'least common multiple'),
    (r'\btich_vo_huong\b', 'dot product'),
    (r'\btich_co_huong\b', 'cross product'),
    (r'\bgia_tri_rieng\b', 'eigenvalue'),
    (r'\bvector_rieng\b', 'eigenvector'),
    (r'\bma_tran_nghich_dao\b', 'inverse matrix'),
    (r'\bhang_ma_tran\b', 'rank of the matrix'),
    (r'\bso_chinh_phuong\b', 'perfect square'),
    (r'\bso_nguyen_to\b', 'prime number'),
    (r'\bnguyen_to_cung_nhau\b', 'coprime'),
    (r'\bhas\s+two\s+solutions\b', 'has two roots'),
    (r'\bhave\s+two\s+solutions\b', 'has two roots'),
    # Tự động chèn mạo từ "the" bị thiếu
    (r'\bof\s+(expression|equation|function|inequality|system|polynomial|sequence|integral|matrix|domain|sphere|series)\b', r'of the \1'),
    (r'\b(Solve|Prove|Simplify|Evaluate)\s+(equation|inequality|expression|system|integral|polynomial)\b', r'\1 the \2'),
    (r'\b(Find|Calculate|Determine|Compute)\s+(domain|area|volume|radius|sum|rank|determinant|eigenvalues?|inverse matrix)\b', r'\1 the \2'),
]

# 3. Từ điển dự phòng khi ngoại tuyến (Offline fallback)
MATH_DICT = {
    "tìm giá trị nhỏ nhất của biểu thức": "Find the minimum value of the expression",
    "tìm giá trị lớn nhất của biểu thức": "Find the maximum value of the expression",
    "tìm giá trị nhỏ nhất": "Find the minimum value",
    "tìm giá trị lớn nhất": "Find the maximum value",
    "tập xác định của hàm số": "domain of the function",
    "tập xác định": "domain",
    "điều kiện xác định": "existence condition",
    "điều kiện": "condition",
    "tiệm cận đứng": "vertical asymptote",
    "tiệm cận ngang": "horizontal asymptote",
    "tiệm cận xiên": "oblique asymptote",
    "đồ thị hàm số": "graph of the function",
    "đồ thị": "graph",
    "điểm cực đại": "local maximum point",
    "điểm cực tiểu": "local minimum point",
    "điểm cực trị": "critical point",
    "cực đại": "local maximum",
    "cực tiểu": "local minimum",
    "cực trị": "extrema",
    "chứng minh bất đẳng thức": "Prove the inequality",
    "chứng minh rằng": "Prove that",
    "giải hệ phương trình": "Solve the system of equations",
    "giải bất phương trình": "Solve the inequality",
    "giải phương trình bậc hai": "Solve the quadratic equation",
    "giải phương trình lượng giác": "Solve the trigonometric equation",
    "giải phương trình": "Solve the equation",
    "rút gọn biểu thức": "Simplify the expression",
    "rút gọn": "Simplify",
    "khai triển": "Expand",
    "phân tích đa thức thành nhân tử": "Factor the polynomial",
    "tính tích phân": "Evaluate the integral",
    "tính giới hạn": "Find the limit",
    "tính đạo hàm": "Calculate the derivative",
    "tính khoảng cách": "Find the distance",
    "tính tổng": "Calculate the sum",
    "tính thể tích": "Calculate the volume",
    "tính diện tích": "Calculate the area",
    "tìm tham số": "Find the parameter",
    "tìm tọa độ véc-tơ": "Find the coordinates of vector",
    "tìm tọa độ": "Find the coordinates",
    "tìm tất cả các": "Find all",
    "tính xác suất": "Calculate the probability",
    "khi chọn ngẫu nhiên": "when randomly choosing",
    "chọn ngẫu nhiên": "randomly choosing",
    "học sinh nữ": "female student",
    "học sinh": "students",
    "có đúng": "there is exactly",
    "biết có": "given there are",
    "cạnh bên": "lateral edge",
    "vuông góc với mặt phẳng": "is perpendicular to plane",
    "mặt phẳng": "plane",
    "mặt cầu": "sphere",
    "có đáy": "with base",
    "là hình vuông cạnh": "being a square with side",
    "hình vuông cạnh": "square with side",
    "hình bình hành": "parallelogram",
    "hình thoi": "rhombus",
    "hình thang": "trapezoid",
    "hình chữ nhật": "rectangle",
    "khoảng cách từ": "the distance from",
    "đến mặt phẳng": "to plane",
    "bán kính": "radius",
    "thể tích": "volume",
    "diện tích": "area",
    "chu vi": "perimeter",
    "tích vô hướng": "dot product",
    "tích có hướng": "cross product",
    "ma trận nghịch đảo": "inverse matrix",
    "hạng của ma trận": "rank of the matrix",
    "định thức của ma trận": "determinant of the matrix",
    "giá trị riêng": "eigenvalue",
    "cấp số cộng": "arithmetic progression",
    "cấp số nhân": "geometric progression",
    "số nguyên dương": "positive integer",
    "số thực dương": "positive real number",
    "số tự nhiên": "natural number",
    "số nguyên tố": "prime number",
    "số chính phương": "perfect square",
    "nguyên tố cùng nhau": "coprime",
    "ước chung lớn nhất": "greatest common divisor",
    "bội chung nhỏ nhất": "least common multiple",
    "số nguyên": "integer",
    "số thực": "real number",
    "bất đẳng thức": "inequality",
    "hệ phương trình": "system of equations",
    "phương trình bậc hai": "quadratic equation",
    "phương trình bậc 2": "quadratic equation",
    "bậc hai": "quadratic",
    "bậc 2": "quadratic",
    "bậc ba": "cubic",
    "bậc 3": "cubic",
    "phương trình lượng giác": "trigonometric equation",
    "phương trình": "equation",
    "biểu thức": "expression",
    "hàm số": "function",
    "dãy số": "sequence",
    "ma trận": "matrix",
    "định thức": "determinant",
    "hình chóp": "pyramid",
    "hình vuông": "square",
    "tam giác": "triangle",
    "đường tròn": "circle",
    "vuông góc": "perpendicular",
    "song song": "parallel",
    "tăng đơn điệu": "monotonically increasing",
    "giảm đơn điệu": "monotonically decreasing",
    "khoảng đồng biến": "increasing interval",
    "khoảng nghịch biến": "decreasing interval",
    "có hai": "has two",
    "xét": "consider",
    "khoảng": "interval",
    "liên tục tại": "continuous at",
    "tính liên tục": "continuity",
    "hội tụ": "converges",
    "phân kỳ": "diverges",
    "chia hết cho": "is divisible by",
    "với giá trị nào của": "for what value of",
    "với mọi": "for all",
    "tồn tại": "there exists",
    "sao cho": "such that",
    "thỏa mãn": "satisfying",
    "trên khoảng đóng": "on the interval",
    "trên đoạn": "on the interval",
    "tại điểm": "at the point",
    "để khi": "that when",
    "để": "that",
    "trong": "among",
    "người": "people",
    "nữ": "females",
    "với": "with",
    "của": "of",
    "và": "and",
    "từ": "from",
    "đến": "to",
    "cạnh": "side",
    "chứng minh": "Prove",
    "tìm": "Find",
    "cho": "Given",
    "giải": "Solve",
    "tính": "Calculate",
}


_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CACHE_PATH = os.path.join(_PROJECT_ROOT, "data", "processed", "vi_en_cache.db")
DEFAULT_CT2_MODEL_DIR = os.path.join(_PROJECT_ROOT, "baselines", "vinai-translate-vi2en-v2-ct2")


class SQLiteTranslationCache:
    """Persistent SQLite cache keyed by masked/disambiguated Vietnamese sentence templates."""

    def __init__(self, db_path: str = DEFAULT_CACHE_PATH):
        self.db_path = db_path
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5.0)

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS translations (
                        cache_key TEXT PRIMARY KEY,
                        en_text TEXT NOT NULL,
                        backend TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def get(self, key: str) -> Optional[str]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT en_text FROM translations WHERE cache_key = ?", (key,)
            ).fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def set(self, key: str, en_text: str, backend: str = "nmt") -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO translations (cache_key, en_text, backend, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        en_text = excluded.en_text,
                        backend = excluded.backend,
                        updated_at = excluded.updated_at
                    """,
                    (key, en_text, backend, time.time()),
                )
        finally:
            conn.close()


class LocalCT2Translator:
    """Optional offline CTranslate2 INT8 wrapper for vinai/vinai-translate-vi2en-v2."""

    def __init__(self, model_dir: Optional[str] = None, src_lang: str = "vi_VN", tgt_lang: str = "en_XX"):
        self.model_dir = model_dir or os.environ.get("MATHIR_CT2_MODEL_DIR", DEFAULT_CT2_MODEL_DIR)
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self._translator: Any = None
        self._tokenizer: Any = None
        self._load_attempted = False

    def is_available(self) -> bool:
        if self._translator is not None and self._tokenizer is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True
        if not os.path.isdir(self.model_dir):
            return False
        try:
            import ctranslate2
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, src_lang=self.src_lang)
            self._translator = ctranslate2.Translator(self.model_dir, device="cpu", compute_type="int8")
            return True
        except Exception:
            self._translator = None
            self._tokenizer = None
            return False

    def translate(self, text: str) -> Optional[str]:
        if not self.is_available():
            return None
        tokenizer = self._tokenizer
        translator = self._translator
        if tokenizer is None or translator is None:
            return None
        try:
            tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
            target_prefix = [[self.tgt_lang]]
            results = translator.translate_batch([tokens], target_prefix=target_prefix)
            if not results or not results[0].hypotheses:
                return None
            out_tokens = results[0].hypotheses[0]
            if out_tokens and out_tokens[0] == self.tgt_lang:
                out_tokens = out_tokens[1:]
            ids = tokenizer.convert_tokens_to_ids(out_tokens)
            return tokenizer.decode(ids, skip_special_tokens=True).strip()
        except Exception:
            return None


_DEFAULT_CACHE: Optional[SQLiteTranslationCache] = None
_DEFAULT_CT2 = LocalCT2Translator()
_GOOGLE_COOLDOWN_UNTIL: float = 0.0


def get_translation_cache(db_path: str = DEFAULT_CACHE_PATH) -> SQLiteTranslationCache:
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None or _DEFAULT_CACHE.db_path != db_path:
        _DEFAULT_CACHE = SQLiteTranslationCache(db_path=db_path)
    return _DEFAULT_CACHE


def extract_formulas(text: str) -> List[str]:
    """Trích danh sách đầy đủ các khối công thức LaTeX theo đúng thứ tự xuất hiện."""
    if not text:
        return []
    return [m.group(0) for m in LATEX_PATTERN.finditer(text)]


def verify_latex_integrity(original_query: str, normalized_query: str) -> bool:
    """Kiểm tra toàn bộ công thức LaTeX trong câu gốc và câu đã dịch trùng khớp 100%."""
    return extract_formulas(original_query) == extract_formulas(normalized_query)


def mask_formulas(text: str, placeholder_prefix: str = "VAR") -> Tuple[str, List[str]]:
    """Tách tất cả khối công thức LaTeX và thay thế bằng placeholder thân thiện NMT (' VARi ')."""
    formulas: List[str] = []

    def _replace(match: re.Match) -> str:
        formulas.append(match.group(0))
        return f" {placeholder_prefix}{len(formulas) - 1} "

    masked_text = LATEX_PATTERN.sub(_replace, text)
    return masked_text, formulas


def expand_shorthand_and_clean(query: str) -> str:
    """Làm sạch lời dẫn khẩu ngữ và bung toàn bộ từ viết tắt toán học tiếng Việt."""
    cleaned = NOISE_PREFIX_PATTERN.sub('', query.strip())
    for pattern, full_phrase in VI_SHORTHAND_MAP.items():
        cleaned = re.sub(pattern, full_phrase, cleaned, flags=re.IGNORECASE)
    return cleaned


def count_meaningful_vi_words(masked_cleaned_text: str) -> int:
    """Đếm số từ lời văn ngoài các placeholder công thức để định tuyến truy vấn."""
    text_only = _ANY_PLACEHOLDER_RE.sub(" ", masked_cleaned_text)
    words = re.findall(r"[a-zA-Z0-9À-ỹ_]+", text_only)
    return len(words)


def strip_untranslated_vi_words(en_masked_text: str) -> str:
    """Loại bỏ các từ gõ sai chính tả/từ lóng tiếng Việt không dịch được để tránh làm nhiễu MathBERT."""
    tokens = en_masked_text.split()
    clean_tokens = [
        t for t in tokens
        if not re.search(VI_ACCENT_CHARS, t, flags=re.IGNORECASE)
    ]
    return " ".join(clean_tokens)


def disambiguate_vi_math(text: str) -> str:
    """Khử đa nghĩa các thuật ngữ toán tiếng Việt trước khi dịch NMT."""
    result = text
    for pattern, repl in VI_DISAMBIGUATION:
        result = re.sub(pattern, repl, result, flags=re.IGNORECASE)
    return result


def canonicalize_en_math(text: str) -> str:
    """Hậu chuẩn hóa tiếng Anh sau dịch theo phong cách chuẩn học thuật MathBERT."""
    result = text
    for pattern, repl in POST_EN_RULES:
        result = re.sub(pattern, repl, result, flags=re.IGNORECASE)
    return result


def apply_math_dictionary(text: str) -> str:
    """Thay thế từ điển toán học cố định khi chạy ngoại tuyến."""
    result = text
    sorted_keys = sorted(MATH_DICT.keys(), key=len, reverse=True)
    for vi_phrase in sorted_keys:
        en_phrase = MATH_DICT[vi_phrase]
        pattern = re.compile(rf'(?<!\w){re.escape(vi_phrase)}(?!\w)', flags=re.IGNORECASE)
        result = pattern.sub(en_phrase, result)
    return result


def translate_text(
    masked_text: str,
    use_cache: bool = True,
    offline_only: Optional[bool] = None,
    cache: Optional[SQLiteTranslationCache] = None,
) -> str:
    """Dịch câu đã che công thức: Cache SQLite -> Local CT2 NMT / GoogleTranslator -> MATH_DICT fallback."""
    disambiguated = re.sub(r"\s+", " ", disambiguate_vi_math(masked_text)).strip()
    if not disambiguated:
        return ""

    if offline_only is None:
        offline_only = os.environ.get("MATHIR_OFFLINE", "").strip().lower() in {"1", "true", "yes"}

    active_cache = (cache or get_translation_cache()) if use_cache else None
    if active_cache is not None:
        cached = active_cache.get(disambiguated)
        if cached is not None:
            return cached

    translated: Optional[str] = None
    backend_used = "dict"

    # 1. Local offline CTranslate2 INT8 (vinai-translate-vi2en-v2) nếu đã cài sẵn
    ct2_out = _DEFAULT_CT2.translate(disambiguated)
    if ct2_out:
        translated = ct2_out
        backend_used = "ct2_int8"

    # 2. Online GoogleTranslator nếu chưa có local CT2, không ở chế độ offline và chưa bị cooldown
    global _GOOGLE_COOLDOWN_UNTIL
    if not translated and not offline_only and time.time() >= _GOOGLE_COOLDOWN_UNTIL:
        try:
            g_out = GoogleTranslator(source='vi', target='en').translate(disambiguated)
            if g_out:
                translated = g_out
                backend_used = "google"
        except Exception as exc:
            # Circuit breaker 60s khi bị Google rate-limit/mất mạng để tránh nghẽn 8s mỗi query
            if "TooManyRequests" in type(exc).__name__ or "TooManyRequests" in str(exc) or "Connection" in type(exc).__name__:
                _GOOGLE_COOLDOWN_UNTIL = time.time() + 60.0
            else:
                _GOOGLE_COOLDOWN_UNTIL = time.time() + 15.0
            translated = None

    if translated:
        final_en = strip_untranslated_vi_words(canonicalize_en_math(translated))
        if active_cache is not None:
            active_cache.set(disambiguated, final_en, backend=backend_used)
        return final_en

    # 3. Dự phòng từ điển tĩnh khi mất mạng hoàn toàn và chưa có cache
    return strip_untranslated_vi_words(canonicalize_en_math(apply_math_dictionary(disambiguated)))


def sanitize_placeholder_spacing(text: str) -> str:
    """Chuẩn hóa khoảng trắng quanh placeholder VARi / MATHTOKENiX trước khi unmask để tránh dính chữ."""
    # Tách chữ dính trước placeholder (VD: GivenVAR0 -> Given VAR0, GivenMATHTOKEN0X -> Given MATHTOKEN0X)
    text = re.sub(r'([a-zA-Z0-9])(VAR\d+|MATHTOKEN\d+X|__\s*MATH_\s*\d+\s*__)', r'\1 \2', text)
    # Tách chữ dính sau placeholder (VD: VAR0for -> VAR0 for, MATHTOKEN0Xfor -> MATHTOKEN0X for)
    text = re.sub(r'(VAR\d+|MATHTOKEN\d+X|__\s*MATH_\s*\d+\s*__)([a-zA-Z])', r'\1 \2', text)
    # Chuẩn hóa biến thể NMT tách khoảng trắng giữa VAR và số (VD: Var 0 -> VAR0)
    text = re.sub(r'\bVAR\s+(\d+)\b', r'VAR\1', text, flags=re.IGNORECASE)
    # Xóa khoảng trắng thừa trước dấu chấm, phẩy
    text = re.sub(r'\s+([.,;:?!])', r'\1', text)
    return re.sub(r'[ \t]+', ' ', text).strip()


sanitize_math_spacing = sanitize_placeholder_spacing


def unmask_formulas(text: str, formulas: List[str]) -> str:
    """Phục hồi chính xác 100% các công thức LaTeX vào đúng vị trí và chuẩn hóa khoảng trắng."""
    text = sanitize_placeholder_spacing(text)

    def _restore(match: re.Match) -> str:
        idx_str = match.group(1) if match.group(1) is not None else (
            match.group(2) if match.group(2) is not None else match.group(3)
        )
        idx = int(idx_str)
        if 0 <= idx < len(formulas):
            return formulas[idx]
        return match.group(0)

    restored = PLACEHOLDER_RESTORE_PATTERN.sub(_restore, text)
    # Fallback thay thế trực tiếp nếu còn sót
    for i, formula in enumerate(formulas):
        restored = restored.replace(f"VAR{i}", formula)
        restored = restored.replace(f"MATHTOKEN{i}X", formula)
        restored = restored.replace(f"__MATH_{i}__", formula)

    # Dọn dẹp khoảng trắng thừa quanh dấu câu cuối cùng
    restored = re.sub(r'\s+([.,;:?!])', r'\1', restored)
    return re.sub(r'[ \t]+', ' ', restored).strip()


def normalize_vi_to_en(
    query: str,
    use_cache: bool = True,
    offline_only: Optional[bool] = None,
    cache: Optional[SQLiteTranslationCache] = None,
) -> str:
    """Hàm chính: Chuẩn hóa câu truy vấn toán học Tiếng Việt sang Tiếng Anh (có cache & kiểm chứng LaTeX)."""
    if not query or not query.strip():
        return query
    masked, formulas = mask_formulas(query)
    cleaned = expand_shorthand_and_clean(masked)
    translated = translate_text(cleaned, use_cache=use_cache, offline_only=offline_only, cache=cache)
    result = unmask_formulas(translated, formulas)

    # Bảo vệ 100% tính toàn vẹn LaTeX: nếu NMT làm rớt/xáo trộn placeholder thì fallback về từ điển tĩnh
    if formulas and not verify_latex_integrity(query, result):
        disambiguated = re.sub(r"\s+", " ", disambiguate_vi_math(cleaned)).strip()
        fallback_en = strip_untranslated_vi_words(canonicalize_en_math(apply_math_dictionary(disambiguated)))
        result = unmask_formulas(fallback_en, formulas)
    return result


def route_query_for_search(
    query: str,
    min_vi_words: int = 2,
    use_cache: bool = True,
    offline_only: Optional[bool] = None,
) -> Tuple[str, bool]:
    """Query Router: nếu có công thức và phần lời văn < min_vi_words thì bỏ qua NMT, đi thẳng bằng LaTeX."""
    if not query or not query.strip():
        return query, True
    masked, formulas = mask_formulas(query)
    cleaned = expand_shorthand_and_clean(masked)
    if formulas and count_meaningful_vi_words(cleaned) < min_vi_words:
        return " ".join(formulas), True
    return normalize_vi_to_en(query, use_cache=use_cache, offline_only=offline_only), False

