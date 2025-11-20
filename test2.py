## feature_text로 변형하여 임베딩 비교한 코드(유사도반영)
# -*- coding: utf-8 -*-
import json
import re
import time
import unicodedata
from pprint import pformat
from typing import Any, Dict, List, Optional, Tuple, Literal

from sqlalchemy import text, bindparam  # expanding bind

# ✅ db_connector에서 필요한 객체 로드
from db_connector import (
    llm,                        # ChatOpenAI (messages API 호환)
    embeddings_model,           # OpenAIEmbeddings(text-embedding-3-large)
    db_engine,                  # SQLAlchemy Engine
    pinecone_client,            # Pinecone(api_key=...)
    PRODUCT_INDEX_NAME,         # "rag-product"
    PRODUCT_NAME_INDEX,         # "product-name"
    INGREDIENT_NAME_INDEX,      # "ingredients-name"
    BRAND_NAME_INDEX,           # "brand-name"
)

# =============================================================================
# Logger
# =============================================================================
class Logger:
    def __init__(self):
        self.t0 = time.time()
        self.step_no = 0
    def section(self, title: str):
        self.step_no += 1
        print(f"\n{'='*80}")
        print(f"[{self.step_no:02d}] {title}")
        print(f"{'-'*80}")
    def kv(self, key: str, value):
        def _short(v):
            if isinstance(v, (list, tuple)):
                if len(v) > 10:
                    return list(v[:10]) + ["..."] + [f"(len={len(v)})"]
                return v
            return v
        print(f"  - {key}: {pformat(_short(value), width=90, compact=True)}")
    def json(self, title: str, obj: dict):
        print(f"  ▷ {title}:")
        print(pformat(obj, width=100, compact=False))
    def sql(self, where_sql: str, having_sql: Optional[str], params: Dict[str, Any]):
        print("  ▷ SQL WHERE")
        print(f"     {where_sql}")
        if having_sql and having_sql.strip():
            print("  ▷ SQL HAVING")
            print("     " + " ".join(having_sql.split()))
        shown = {}
        for k, v in params.items():
            if isinstance(v, tuple):
                vv = list(v)
                if len(vv) > 10:
                    vv = vv[:10] + ["..."] + [f"(len={len(v)})"]
                shown[k] = vv
            else:
                shown[k] = v
        print("  ▷ SQL PARAMS")
        print(pformat(shown, width=100, compact=True))
    def sample_rows(
        self,
        rows: List[Dict],
        n: int = 10,
        score_map: Optional[Dict[int, float]] = None
    ):
        print(f"  ▷ SAMPLE ROWS (showing up to {n})")
        for r in rows[:n]:
            pid = r.get("pid")
            bn = r.get("brand")
            pn = r.get("product_name")
            pr = r.get("price_krw")
            ct = r.get("category")
            if score_map is not None and pid is not None:
                sim = score_map.get(int(pid))
                if sim is not None:
                    print(f"    • [{bn}] {pn} | {pr}원 | {ct} | pid={pid} | sim={sim:.4f}")
                    continue
            print(f"    • [{bn}] {pn} | {pr}원 | {ct} | pid={pid}")
    def done(self):
        print(f"\n{'='*80}")
        print(f"[DONE] elapsed: {time.time()-self.t0:.2f}s")
        print(f"{'='*80}\n")

LOG = Logger()

# =============================================================================
# Pinecone 인덱스
# =============================================================================
feature_index         = pinecone_client.Index(PRODUCT_INDEX_NAME)
product_name_index    = pinecone_client.Index(PRODUCT_NAME_INDEX)
ingredient_name_index = pinecone_client.Index(INGREDIENT_NAME_INDEX)
brand_name_index      = pinecone_client.Index(BRAND_NAME_INDEX)

# =============================================================================
# 카테고리 표준/동의어 + 엄격 탐지
# =============================================================================
CATEGORY_TERMS = {
    "파우더/팩트","블러셔","쉐이딩","메이크업 픽서","컨실러","프라이머/베이스",
    "쿠션","파운데이션","BB/CC","하이라이터","염색/다운펌",
    "클렌징밤","클렌징오일","클렌징폼/젤","클렌징워터","클렌징밀크/크림",
    "클렌징 비누","팩클렌저",
    "워시오프팩","필오프팩","슬리핑팩","모델링팩","시트팩",
    "크림","아이크림","에센스/세럼/앰플","스킨/토너","로션","올인원",
    "미스트/픽서","페이스오일","선스틱","선크림"
}
CATEGORY_SYNONYMS = {
    "클렌저":"클렌징폼/젤","클렌징 폼":"클렌징폼/젤","클렌징 젤":"클렌징폼/젤","클렌징 폼/젤":"클렌징폼/젤",
    "클렌징 밀크":"클렌징밀크/크림","클렌징 크림":"클렌징밀크/크림","클렌징 워터":"클렌징워터",
    "클렌징 오일":"클렌징오일","클렌징 밤":"클렌징밤","클렌징 비누":"클렌징 비누","팩 클렌저":"팩클렌저",
    "워시오프 팩":"워시오프팩","필오프 팩":"필오프팩","슬리핑 팩":"슬리핑팩","모델링 팩":"모델링팩","시트 팩":"시트팩","팩":"시트팩",
    "파우더":"파우더/팩트","팩트":"파우더/팩트","프라이머":"프라이머/베이스","베이스":"프라이머/베이스",
    "쿠션팩트":"쿠션","쿠션 파운데이션":"쿠션","파데":"파운데이션","비비":"BB/CC","씨씨":"BB/CC",
    "메이크업픽서":"메이크업 픽서","픽서":"메이크업 픽서",
    "수분크림":"크림","진정크림":"크림","보습크림":"크림","크림류":"크림","아이 크림":"아이크림",
    "세럼":"에센스/세럼/앰플","앰플":"에센스/세럼/앰플","에센스":"에센스/세럼/앰플",
    "스킨":"스킨/토너","토너":"스킨/토너","올인원 로션":"올인원","올인원 제품":"올인원","미스트":"미스트/픽서","페이스 오일":"페이스오일",
    "썬크림":"선크림","선블록":"선크림","썬블록":"선크림","자외선차단제":"선크림","선스프레이":"선크림","선젤":"선크림","선 스틱":"선스틱",
}
STRICT_CATEGORY_MODE = True

def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.lower()
    s = re.sub(r"\s+", "", s)
    return s

_CATEGORY_KEYS_SORTED = sorted(
    list(CATEGORY_SYNONYMS.keys()) + list(CATEGORY_TERMS),
    key=lambda x: len(_norm_text(x)), reverse=True
)

def strict_category_from_query(user_query: str) -> Optional[str]:
    qn = _norm_text(user_query)
    for raw_key in _CATEGORY_KEYS_SORTED:
        keyn = _norm_text(raw_key)
        if keyn in qn:
            if raw_key in CATEGORY_SYNONYMS: return CATEGORY_SYNONYMS[raw_key]
            if raw_key in CATEGORY_TERMS:    return raw_key
    return None

def normalize_category(raw: Optional[str]) -> Optional[str]:
    if not raw: return None
    key = _norm_text(raw)
    for k, v in CATEGORY_SYNONYMS.items():
        if _norm_text(k) == key: return v
    for t in CATEGORY_TERMS:
        if _norm_text(t) == key: return t
    return None

# =============================================================================
# 0) LLM 의도 분류기 (최초 라우팅 전용)
# =============================================================================
Intent = Literal["PRODUCT_FIND", "GENERAL"]

_INTENT_SYSTEM = (
    "너는 화장품 챗봇의 라우터다. 사용자 한 문장을 보고 의도를 분류하라.\n"
    "반드시 아래 둘 중 하나의 JSON만 출력한다.\n"
    '{"intent":"PRODUCT_FIND"}  또는  {"intent":"GENERAL"}\n\n'
    "- PRODUCT_FIND: 제품 추천/탐색/비교/대체/찾기/구매 의도 또는 카테고리/브랜드/가격/피처 요구가 있는 경우.\n"
    "- GENERAL: 성분/원리/차이/부작용/루틴/상식 등 정보형 질문 또는 단순 대화.\n"
    "- 헷갈리면 GENERAL."
)

def _safe_json_extract(text: str) -> Optional[dict]:
    if not text: return None
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if not m: m = re.findall(r"```\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for block in m:
        try: return json.loads(block)
        except Exception: pass
    first, last = text.find("{"), text.rfind("}")
    if 0 <= first < last:
        try: return json.loads(text[first:last+1])
        except Exception: return None
    return None

def decide_intent_with_llm(user_query: str) -> Intent:
    resp = llm.invoke([
        {"role":"system","content":_INTENT_SYSTEM},
        {"role":"user","content": f"문장: {user_query}\n위 지침에 따라 의도만 JSON으로 답하라."}
    ])
    data = _safe_json_extract((getattr(resp,"content","") or "").strip()) or {}
    intent = (data.get("intent") or "GENERAL").upper()
    return "PRODUCT_FIND" if intent == "PRODUCT_FIND" else "GENERAL"

# =============================================================================
# 1) LLM 파서 (추천 경로에서만 호출)
# =============================================================================
_EXTRACT_SYSTEM = (
    "너는 화장품 추천 챗봇의 질의 파서다. "
    "사용자 문장에서 아래 항목들을 JSON으로 정확히 추출한다. "
    "모르면 null 또는 빈 배열을 사용하고, 숫자는 정수로만 반환한다. "
    "brand는 브랜드명, product는 '정식 제품명(모델명)'일 때만 추출하며, "
    "category는 별도의 규칙으로 감지된다(너는 추출하지 말 것)."
)
_EXTRACT_TMPL = """
사용자 질의: "{q}"

아래 스키마로만 JSON 출력:
{
  "brand": string|null,
  "product": string|null,
  "ingredients": string[],
  "features": string[],
  "price_range": [int|null, int|null]
}
규칙:
- product는 실제 제품명(모델명)만 넣어.
- "만원대" 등은 원 단위로 변환(예: 3만원대 → [30000, 39999]).
- "이하/이상"은 [0, n] 또는 [n, null].
- 가격 모르면 [null, null].
- 꼭 유효한 JSON만 출력(설명/텍스트 금지).
"""

def _default_parsed() -> Dict[str, Any]:
    return {"brand": None, "product": None, "category": None,
            "ingredients": [], "features": [], "price_range": (None, None)}

def extract_with_llm(user_query: str) -> Dict[str, Any]:
    prompt = _EXTRACT_TMPL.replace("{q}", user_query)
    resp = llm.invoke([
        {"role":"system","content":_EXTRACT_SYSTEM},
        {"role":"user","content": prompt}
    ])
    data = _safe_json_extract((getattr(resp,"content","") or "").strip())
    if data is None:
        resp2 = llm.invoke([
            {"role":"system","content":_EXTRACT_SYSTEM},
            {"role":"user","content":"직전 응답이 JSON이 아닙니다. 위 스키마로 JSON만 출력하세요."}
        ])
        data = _safe_json_extract((getattr(resp2,"content","") or "").strip())
    if data is None: data = _default_parsed()

    brand       = data.get("brand") or None
    product     = data.get("product") or None
    ingredients = [str(s).strip() for s in (data.get("ingredients") or []) if str(s).strip()]
    features    = [str(s).strip() for s in (data.get("features") or []) if str(s).strip()]
    pr          = data.get("price_range") or [None, None]
    def _i(x): return int(x) if (x is not None) else None
    price_range = (_i(pr[0]), _i(pr[1])) if isinstance(pr,(list,tuple)) and len(pr)==2 else (None,None)
    category = strict_category_from_query(user_query) if STRICT_CATEGORY_MODE else None

    return {"brand": brand, "product": product, "category": category,
            "ingredients": ingredients, "features": features, "price_range": price_range}

# =============================================================================
# 2) 임베딩 & 인덱스 헬퍼
# =============================================================================
def embed_query(text_: str) -> List[float]:
    return embeddings_model.embed_query(text_)

def resolve_brand_name(raw: Optional[str]) -> Optional[str]:
    if not raw: return None
    vec = embed_query(raw)
    res = brand_name_index.query(vector=vec, top_k=1, include_metadata=True)
    if not res.get("matches"): return None
    return (res["matches"][0].get("metadata") or {}).get("brand")

def resolve_product_pid_candidates(raw: Optional[str], top_k: int = 5) -> List[int]:
    if not raw: return []
    vec = embed_query(raw)
    res = product_name_index.query(vector=vec, top_k=top_k, include_metadata=False)
    return [int(m["id"]) for m in (res.get("matches") or [])]

def resolve_ingredient_ids(tokens: Optional[List[str]]) -> List[int]:
    if not tokens: return []
    out: List[int] = []
    for t in tokens:
        vec = embed_query(t)
        res = ingredient_name_index.query(vector=vec, top_k=1, include_metadata=False)
        if res.get("matches"): out.append(int(res["matches"][0]["id"]))
    return list(dict.fromkeys(out))

def feature_candidates_from_text(text_for_search: str, top_k: int = 300) -> Tuple[List[int], Dict[int, float]]:
    vec = embed_query(text_for_search)
    res = feature_index.query(vector=vec, top_k=top_k, include_metadata=False)
    pids, scores = [], {}
    for m in (res.get("matches") or []):
        pid = int(m["id"])
        pids.append(pid); scores[pid] = float(m["score"])
    return pids, scores

def dedup_keep_best(candidate_pids: List[int], score_map: Dict[int, float]) -> Tuple[List[int], Dict[int, float]]:
    best: Dict[int, float] = {}
    for pid in candidate_pids:
        s = float(score_map.get(int(pid), 0.0))
        if (pid not in best) or (s > best[pid]): best[pid] = s
    unique_sorted_pids = sorted(best.keys(), key=lambda x: -best[x])
    return unique_sorted_pids, best

# =============================================================================
# 3) RDB 유틸
# =============================================================================
def rdb_filter(
    candidate_pids: Optional[List[int]],
    brand: Optional[str],
    product_pid: Optional[int],
    ingredient_ids: Optional[List[int]],
    price_range: Optional[Tuple[Optional[int], Optional[int]]],
    category: Optional[str],
    limit: int = 30
) -> List[Dict]:
    candidate_pids = candidate_pids or []
    ingredient_ids = ingredient_ids or []
    minp, maxp = price_range or (None, None)

    where_clauses = ["1=1"]
    params: Dict[str, Any] = {
        "brand": brand, "product_pid": product_pid, "category": category,
        "minp": minp, "maxp": maxp, "limit": limit,
    }
    if candidate_pids:
        where_clauses.append("p.pid IN :pids"); params["pids"] = tuple(candidate_pids)

    where_clauses.append("(:brand IS NULL OR p.brand = :brand)")
    where_clauses.append("(:product_pid IS NULL OR p.pid = :product_pid)")
    where_clauses.append("(:category IS NULL OR p.category = :category)")
    where_clauses.append("(:minp IS NULL OR p.price_krw >= :minp)")
    where_clauses.append("(:maxp IS NULL OR p.price_krw <= :maxp)")

    having_clause = ""
    binds = []
    if ingredient_ids:
        where_clauses.append("m.ingredient_id IN :ingredient_ids")
        params["ingredient_ids"] = tuple(ingredient_ids); params["ing_cnt"] = len(ingredient_ids)
        having_clause = """
            HAVING COUNT(DISTINCT CASE WHEN m.ingredient_id IN :ingredient_ids THEN m.ingredient_id END) = :ing_cnt
        """
        binds.append(bindparam("ingredient_ids", expanding=True))

    where_sql = " AND ".join(where_clauses)
    LOG.section("RDB FILTER"); LOG.sql(where_sql, having_clause, params)

    sql = text(f"""
        SELECT p.pid, p.brand, p.product_name, p.price_krw, p.category, p.rag_text
        FROM product_data_chain AS p
        LEFT JOIN product_ingredient_map AS m ON m.product_pid = p.pid
        WHERE {where_sql}
        GROUP BY p.pid, p.brand, p.product_name, p.price_krw, p.category, p.rag_text
        {having_clause}
        ORDER BY (p.price_krw IS NULL) ASC, p.price_krw ASC, p.pid
        LIMIT :limit
    """)
    if "pids" in params: binds.append(bindparam("pids", expanding=True))
    if binds: sql = sql.bindparams(*binds)

    try:
        with db_engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().all()
        LOG.kv("rows_count", len(rows)); LOG.sample_rows(rows, n=10)
        return [dict(r) for r in rows]
    except Exception as e:
        LOG.kv("ERROR", repr(e)); LOG.kv("PARAMS_AGAIN", params); return []

def rdb_fetch_by_pids(pids: List[int], limit: int = 30) -> List[Dict]:
    if not pids: return []
    LOG.section("RDB FETCH BY PIDS"); LOG.kv("request_count", len(pids)); LOG.kv("sample_pids", pids[:10])
    sql = text("""
        SELECT p.pid, p.brand, p.product_name, p.price_krw, p.category, p.rag_text
        FROM product_data_chain AS p
        WHERE p.pid IN :pids
        LIMIT :limit
    """).bindparams(bindparam("pids", expanding=True))
    try:
        with db_engine.connect() as conn:
            rows = conn.execute(sql, {"pids": tuple(pids), "limit": limit}).mappings().all()
        items = [dict(r) for r in rows]
        by_pid = {it["pid"]: it for it in items}
        ordered = [by_pid[pid] for pid in pids if pid in by_pid]
        LOG.kv("rows_count", len(ordered))
        return ordered[:limit]
    except Exception as e:
        LOG.kv("ERROR", repr(e)); return []

def rdb_fetch_rag_texts(pids: List[int]) -> List[Dict]:
    if not pids: return []
    sql = text("""
        SELECT p.pid, p.rag_text
        FROM product_data_chain AS p
        WHERE p.pid IN :pids
    """).bindparams(bindparam("pids", expanding=True))
    try:
        with db_engine.connect() as conn:
            rows = conn.execute(sql, {"pids": tuple(pids)}).mappings().all()
        return [dict(r) for r in rows]
    except Exception:
        return []

# =============================================================================
# 4) 검색 파이프라인 (추천 경로 내부)
# =============================================================================
def is_info_scarce(parsed: Dict) -> bool:
    feats_empty = not (parsed.get("features"))
    pr = parsed.get("price_range") or (None, None)
    has_filters = any([
        parsed.get("brand"), parsed.get("product"), parsed.get("category"),
        (parsed.get("ingredients") or []), any(pr)
    ])
    return feats_empty and not has_filters

def _price_key(v: Optional[int]) -> int:
    return v if v is not None else 10**12

def search_pipeline_from_parsed(parsed: Dict[str, Any], user_query: str, use_raw_for_features: bool = True) -> Dict[str, Any]:
    if is_info_scarce(parsed):
        return {
            "parsed": parsed,
            "normalized": {"brand": None, "product_pid": None, "ingredient_ids": [], "category": None},
            "results": [],
            "message": "조금만 더 구체적으로 말씀해 주세요. 예) ‘브랜드: 라네즈, 나이아신아마이드 포함’ / ‘선크림, 2만원대, 끈적임 없음’"
        }

    # 1) 정규화
    brand_norm  = resolve_brand_name(parsed.get("brand"))
    pid_cands   = resolve_product_pid_candidates(parsed.get("product"), top_k=5)
    product_pid = None
    if pid_cands and brand_norm:
        with db_engine.connect() as conn:
            row = conn.execute(
                text("SELECT pid FROM product_data_chain WHERE brand = :b AND pid IN :p LIMIT 1")
                .bindparams(bindparam("p", expanding=True)),
                {"b": brand_norm, "p": tuple(pid_cands)}
            ).first()
            if row: product_pid = int(row[0])
    elif pid_cands:
        product_pid = int(pid_cands[0])

    ingredient_ids = resolve_ingredient_ids(parsed.get("ingredients"))

    # 2) 분기
    has_features = bool(parsed.get("features"))
    pr = parsed.get("price_range") or (None, None)
    has_hardfilter = any([brand_norm, product_pid, ingredient_ids, any(pr), parsed.get("category")])

    # 후보 생성
    rows: List[Dict] = []
    sim_map_for_log: Optional[Dict[int, float]] = None  # ← 유사도 로그용 추가

    if has_features:
        feature_text = " ".join(parsed.get("features") or []) or user_query  # features 없으면 원문으로 폴백
        candidate_pids_raw, score_map_raw = feature_candidates_from_text(feature_text, top_k=300)
        candidate_pids, score_map = dedup_keep_best(candidate_pids_raw, score_map_raw)
        sim_map_for_log = score_map  # ← 유사도 맵 저장

        if has_hardfilter:
            rows = rdb_filter(candidate_pids=candidate_pids, brand=brand_norm, product_pid=product_pid,
                              ingredient_ids=ingredient_ids, price_range=parsed.get("price_range"),
                              category=parsed.get("category"), limit=30)
            if rows:
                rows.sort(key=lambda r: (-(score_map.get(int(r["pid"]), 0.0)),
                                         _price_key(r.get("price_krw")), int(r["pid"])))
        else:
            if candidate_pids:
                candidate_pids = sorted(candidate_pids, key=lambda pid: -(score_map.get(int(pid), 0.0)))
                rows = rdb_fetch_by_pids(candidate_pids[:30], limit=30)
                if rows:
                    rows.sort(key=lambda r: (-(score_map.get(int(r["pid"]), 0.0)),
                                             _price_key(r.get("price_krw")), int(r["pid"])))
            else:
                rows = []
    else:
        rows = rdb_filter(candidate_pids=None, brand=brand_norm, product_pid=product_pid,
                          ingredient_ids=ingredient_ids, price_range=parsed.get("price_range"),
                          category=parsed.get("category"), limit=30)
        
    # ✅ rows 계산이 끝난 뒤 공통 지점: 최종 정렬 결과 샘플 로그
    if rows:
        LOG.section("FINAL ORDER (TOP 10)")
        LOG.sample_rows(rows, n=10, score_map=sim_map_for_log)  # ← 유사도 점수 동시 표기

    return {
        "parsed": parsed,
        "normalized": {"brand": brand_norm, "product_pid": product_pid,
                       "ingredient_ids": ingredient_ids, "category": parsed.get("category")},
        "results": rows
    }

# =============================================================================
# 5) 출력 생성 (상위 5 → 3개, rag_text만으로 요약)
# =============================================================================
_FINALIZE_FROM_RAG_SYSTEM = (
    "너는 화장품 추천 챗봇이다. 아래 입력의 'items'는 pid별 제품 설명 원문(rag_text)만 포함한다.\n"
    "중요: 선택과 설명은 오직 rag_text에서 확인 가능한 사실만 사용하라. 추정/창작/과장 금지.\n"
    "출력 형식: 정확히 3줄, 각 줄은 '상품명: 설명' 형태. 설명은 80자 이내.\n"
    "rag_text 내에서 확인 가능한 공식 제품명을 사용하라.\n"
    "3개 미만이면 가능한 개수만 출력하되, 여분 문장 없이 해당 줄들만 출력."
    "기능/수치는 rag_text에 명시된 경우에만 언급하라.\n"
)

_FINALIZE_FROM_RAG_TMPL = """
[사용자 질의]
{q}

[items]  # 최대 5개
{items}

지시사항:
- 사용자 질의와 가장 잘 맞는 3개를 고르되, 선택 판단도 rag_text 내용에서만 가능해야 함.
- 각 항목은 '상품명: 설명(80자 이내)' 한 줄.
- 번호, 불릿, 추가 텍스트 금지. 정해진 3줄(또는 가능한 줄 수)만 반환.
"""

def finalize_from_rag_texts(user_query: str, results: List[Dict[str, Any]]) -> str:
    # 상위 5개 pid와 rag_text만 준비
    top5 = results[:5]
    items = []
    for r in top5:
        items.append({
            "pid": r.get("pid"),
            "rag_text": (r.get("rag_text") or "")[:2000]  # 토큰 보호
        })
    prompt = _FINALIZE_FROM_RAG_TMPL.format(
        q=user_query,
        items=json.dumps(items, ensure_ascii=False, indent=2)
    )
    resp = llm.invoke([
        {"role":"system","content":_FINALIZE_FROM_RAG_SYSTEM},
        {"role":"user","content":prompt}
    ])
    return (getattr(resp,"content","") or "").strip()

# =============================================================================
# 6) 일반 질의용
# =============================================================================
_GENERAL_SYSTEM = (
    "너는 화장품 성분/제품/화장품성분 정보에 특화된 한국어 어시스턴트다. "
    "과장 없이 사실 위주로 간결하게 설명하고, 필요하면 간단한 팁을 덧붙인다."
    "질문이 화장품, 스킨케어, 뷰티, 성분, 피부 관련이 아니면 "
    "답변하지 말고 다음과 같이만 응답하라: "
    "'죄송하지만 저는 화장품 관련 질문에만 답변드릴 수 있어요.'"
)
_GENERAL_TMPL = """
아래 질문에 대해 화장품/피부관리 관점에서 핵심만 간결하게 5~7문장으로 설명해줘.
- 성분, 원리, 제품, 사용 순서, 루틴, 주의점 중 해당되는 내용을 중심으로
- 너무 단정적인 표현(보장, 치료, 의학적 효과)은 피하라
질문: {q}
"""

def generate_general_answer(user_query: str) -> str:
    resp = llm.invoke([
        {"role":"system","content":_GENERAL_SYSTEM},
        {"role":"user","content":_GENERAL_TMPL.format(q=user_query)}
    ])
    return (getattr(resp,"content","") or "").strip()

# =============================================================================
# 7) 엔트리포인트: LLM 라우팅 → (추천) 파싱 → 검색 → rag_text만으로 최종 3줄
# =============================================================================
def answer(user_query: str) -> Dict[str, Any]:
    LOG.section("LLM ROUTER"); LOG.kv("query", user_query)
    intent = decide_intent_with_llm(user_query)     # LLM 호출 1
    LOG.kv("intent", intent)

    if intent == "GENERAL":
        txt = generate_general_answer(user_query)   # LLM 호출 2 (최종)
        return {"intent":"GENERAL", "text": txt}

    # intent == PRODUCT_FIND
    parsed = extract_with_llm(user_query)           # LLM 호출 2 (파싱)
    LOG.json("parsed", parsed)

    out = search_pipeline_from_parsed(parsed, user_query, use_raw_for_features=True)
    rows = out.get("results") or []
    if not rows:
        return {
            "intent": "PRODUCT_FIND",
            "text": (
            "죄송합니다. 조건에 맞는 제품을 찾을 수 없습니다.\n"
            "입력하신 조건이 너무 구체적이거나, "
            "해당 제품이 현재 데이터베이스에 없을 수도 있습니다.\n"
            "필터(브랜드, 성분, 가격 등)를 조금 완화해서 다시 시도해 보세요."
            ),
            "data": out
        }
    # ✅ 최종 출력: 상위 5→3 선택 + rag_text에서만 요약 (정확히 3줄, '상품명: 설명')
    final_text = finalize_from_rag_texts(user_query=user_query, results=rows)  # LLM 호출 3
    return {"intent":"PRODUCT_FIND", "text": final_text, "data": out}

# =============================================================================
# 8) 간단 테스트
# =============================================================================
if __name__ == "__main__":
    tests = [
        ("RAG-ONLY-1", "가벼운 제형에 잘 흡수되고 끈적임 없는 제품 추천"),
        ("RAG+CAT-3", "끈적임 적은 썬크림 추천"),
        ("RAG+PRICE-2", "흡수 빠르고 산뜻한데 2만~3만5천원 추천"),
        # ("RAG+ING-1", "자극 적고 촉촉한데 히알루론산 들어간 제품 추천"),
        # ("RAG+BRAND-1", "산뜻하고 가벼운 사용감의 라네즈 제품 추천 "),
        # ("RAG+PROD-2", "‘닥터지 그린 마일드 업 선’ 제품 알려줘"),
        # ("RAG+CAT+ING+PRICE-1", "토너, 히알루론산 포함, 3만원대, 가벼운 사용감 추천"),
        # ("MAX-1", "라네즈, 크림, 히알루론산 포함, 3만~4만, 가벼운 제형 알려줘"),
        # ("RDB-ONLY-3", "히알루론산 포함 선크림 추천"),
        # ("CAT-SYN-1", "끈적임 적은 파데 추천"),
        # ("PRICE-3", "5만원 이하 추천"),
        # ("NORM-1", "   가   벼 운   제 형 ,  흡 수 빠 름  추천"),
    ]
    for tag, q in tests:
        print("\n" + "="*100)
        print(f"[RUN] {tag} → {q}")
        print("="*100)
        out = answer(q)
        print("\n=== Intent ===", out["intent"])
        print("\n=== Text ===")
        print(out["text"])
        if out["intent"] == "PRODUCT_FIND":
            print("\n=== Top Results (up to 5 / with rag_text) ===")
            for r in (out["data"].get("results") or [])[:5]:
                print(f"[{r['brand']}] {r['product_name']} | {r['price_krw']}원 | {r['category']} (pid={r['pid']})")
