from db_connector import (
    llm,
    embeddings_model,
    ingredient_name_pinecone_index,
    db_engine
)
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from sqlalchemy import text
import re

# ========================================
# 0️⃣ 카테고리 매핑
# ========================================
CATEGORY_LIST = {
    "파우더": "파우더/팩트", "팩트": "파우더/팩트",
    "블러셔": "블러셔", "쉐이딩": "쉐이딩",
    "메이크업 픽서": "메이크업 픽서",
    "컨실러": "컨실러",
    "프라이머": "프라이머/베이스", "베이스": "프라이머/베이스",
    "쿠션": "쿠션", "파운데이션": "파운데이션",
    "BB": "BB/CC", "CC": "BB/CC",
    "하이라이터": "하이라이터",
    "염색": "염색/다운펌", "다운펌": "염색/다운펌",
    "클렌징밤": "클렌징밤", "클렌징오일": "클렌징오일",
    "클렌징폼": "클렌징폼/젤", "폼클렌저": "클렌징폼/젤", "젤클렌저": "클렌징폼/젤",
    "클렌징워터": "클렌징워터",
    "클렌징밀크": "클렌징밀크/크림", "밀크클렌저": "클렌징밀크/크림", "클렌징크림": "클렌징밀크/크림",
    "클렌징 비누": "클렌징 비누", "팩클렌저": "팩클렌저",
    "워시오프팩": "워시오프팩", "필오프팩": "필오프팩", "슬리핑팩": "슬리핑팩",
    "모델링팩": "모델링팩", "시트팩": "시트팩",
    "크림": "크림", "아이크림": "아이크림",
    "에센스": "에센스/세럼/앰플", "세럼": "에센스/세럼/앰플", "앰플": "에센스/세럼/앰플",
    "스킨": "스킨/토너", "토너": "스킨/토너",
    "로션": "로션", "올인원": "올인원",
    "미스트": "미스트/픽서", "페이스오일": "페이스오일",
    "선스틱": "선스틱", "선크림": "선크림"
}

MASK_PACK_KEYWORDS = ["팩", "마스크", "마스크팩"]
SPECIFIC_PACKS = ["워시오프팩", "필오프팩", "슬리핑팩", "모델링팩", "시트팩"]

# ========================================
# 1️⃣ 질문에서 카테고리 추출
# ========================================
def extract_category_from_question(question: str) -> dict | None:
    question_lower = question.lower()
    # 1️⃣ 구체적인 팩 종류 먼저 검사
    for specific_pack in SPECIFIC_PACKS:
        pattern = re.compile(rf"\b{re.escape(specific_pack.lower())}\b", re.IGNORECASE)
        if pattern.search(question_lower):
            filter_dict = {"category": {"$eq": specific_pack}}
            print(f"[카테고리 필터 적용] 구체적 팩 종류 → $eq 필터: {filter_dict}")
            return filter_dict
    # 2️⃣ 길이가 긴 키워드 먼저 검사
    for keyword, mapped_cat in sorted(CATEGORY_LIST.items(), key=lambda x: -len(x[0])):
        if keyword.lower() in question_lower:
            if keyword in MASK_PACK_KEYWORDS:
                filter_dict = {"category": {"$in": SPECIFIC_PACKS}}
            else:
                filter_dict = {"category": {"$eq": mapped_cat}}
            print(f"[카테고리 필터 적용] {keyword} → {filter_dict}")
            return filter_dict

    print("[카테고리 필터] 카테고리 없음 → 필터 미적용")
    return None

# ========================================
# 2️⃣ 시나리오 2 LLM 프롬프트
# ========================================
scenario2_prompt = ChatPromptTemplate.from_template("""
당신은 친절한 뷰티 어시스턴트입니다.
사용자가 요청한 성분 '{ingredient}'만 기준으로
다음 제품 정보 중 가장 적합한 제품 1개를 선택하고,
제품의 rag_text를 자연스럽게 풀어 특징과 장점을 설명하세요.
다른 성분은 언급하지 마세요.
제품 정보 외 다른 내용은 절대 추가하지 마세요.

[사용자 요청 성분]
{ingredient}

[제품 후보]
{context}

[출력 예시]
제품명: ...
브랜드: ...
가격: ...
카테고리: ...
특징 및 장점: ...
사용자 요청 성분: {ingredient}
주의 성분: ...
""")

# ========================================
# 3️⃣ Vector DB 성분 후보 검색
# ========================================
def retrieve_candidate_ingredients(entity: str, top_k: int = 5) -> list[str]:
    try:
        print(f"[VectorDB 검색] 입력 성분: {entity}")
        query_vector = embeddings_model.embed_query(entity)
        res = ingredient_name_pinecone_index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True
        )
        candidates = [
            match["metadata"]["ingredient_name"]
            for match in res.get("matches", [])
            if "metadata" in match and "ingredient_name" in match["metadata"]
        ]
        print(f"[VectorDB 후보] {candidates}")
        return candidates
    except Exception as e:
        print(f"[오류] 후보 성분 검색 실패: {e}")
        return []

# ========================================
# 4️⃣ LLM으로 최종 성분 선택
# ========================================
def select_ingredient_with_llm(user_entity: str, candidates: list[str]) -> str:
    if not candidates:
        print(f"[LLM 선택] 후보 없음 → 입력 성분 사용: {user_entity}")
        return user_entity
    ingredient_selector_prompt = ChatPromptTemplate.from_template("""
사용자가 요청한 성분 '{ingredient}'과 유사한 후보 {candidates} 중
사용자의 의도에 가장 적합한 성분을 1개만 선택하세요.
출력은 반드시 선택된 성분명만 작성하세요.
""")
    prompt_text = ingredient_selector_prompt.format_prompt(
        ingredient=user_entity,
        candidates=candidates
    ).to_string()
    final_entity = llm.invoke(prompt_text).content.strip()
    print(f"[LLM 선택] 입력 성분: {user_entity}, 최종 선택: {final_entity}")
    return final_entity

# ========================================
# 5️⃣ RDB에서 성분 + 카테고리 포함 제품 검색
# ========================================
def get_products_by_ingredient(ingredient: str, category: str = None, limit: int = 5) -> list[dict]:
    print(f"[RDB 검색] 성분: {ingredient}, 카테고리: {category}")
    base_query = """
        SELECT product_name, brand, price_krw, category, ingredients, rag_text, danger_ingredients
        FROM product_data_chain
        WHERE REPLACE(ingredients, ' ', '') LIKE :ingredient
    """
    if category:
        base_query += " AND category = :category"
    base_query += " LIMIT :limit;"
    
    params = {"ingredient": f"%{ingredient.replace(' ', '')}%", "limit": limit}
    if category:
        params["category"] = category
    
    try:
        with db_engine.connect() as conn:
            result = conn.execute(text(base_query), params)
            rows = result.mappings().all()
            print(f"[RDB 검색 결과] {len(rows)}개 제품 발견")
            return [dict(r) for r in rows]
    except Exception as e:
        print(f"[RDB 오류] 성분 검색 중 오류 발생: {e}")
        return []

# ========================================
# 6️⃣ 최종 제품 조회 로직
# ========================================
def retrieve_products_by_entity(entity: str, question: str = None, top_n: int = 5) -> str:
    # 질문에서 카테고리 추출
    category_filter = None
    if question:
        filter_dict = extract_category_from_question(question)
        category_filter = filter_dict.get("category", {}).get("$eq") if filter_dict else None
    
    print(f"[최종 조회 시작] 입력 성분: {entity}, 카테고리 필터: {category_filter}")
    
    # 1️⃣ RDB 검색
    products = get_products_by_ingredient(entity, category=category_filter, limit=top_n)
    if products:
        return "\n\n".join(["\n".join([f"{k}: {v}" for k, v in p.items()]) for p in products])
    
    # 2️⃣ Vector DB 후보 검색
    candidates = retrieve_candidate_ingredients(entity, top_k=5)
    if not candidates:
        return "관련 제품을 찾을 수 없습니다."
    
    # 3️⃣ 후보 중 최적 성분 선택
    final_entity = select_ingredient_with_llm(entity, candidates)
    
    # 4️⃣ 최종 RDB 검색
    products = get_products_by_ingredient(final_entity, category=category_filter, limit=top_n)
    if products:
        return "\n\n".join(["\n".join([f"{k}: {v}" for k, v in p.items()]) for p in products])
    
    return "관련 제품을 찾을 수 없습니다."

# ========================================
# 7️⃣ 체인 구성
# ========================================
chain2 = (
    {
        "ingredient": RunnableLambda(lambda data: data["entity"]),
        "context": RunnableLambda(lambda data: retrieve_products_by_entity(
            data["entity"],
            question=data.get("question"),
            top_n=5
        ))
    }
    | scenario2_prompt
    | llm
    | StrOutputParser()
)

print("✅ 시나리오 2 체인 로드 완료 (성분 기반 RDB + VectorDB 혼합 검색, 카테고리 필터 포함)")
