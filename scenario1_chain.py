from db_connector import (
    llm,
    embeddings_model,
    product_pinecone_index,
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
    # 메이크업
    "파우더": "파우더/팩트",
    "팩트": "파우더/팩트",
    "블러셔": "블러셔",
    "쉐이딩": "쉐이딩",
    "메이크업 픽서": "메이크업 픽서",
    "컨실러": "컨실러",
    "프라이머": "프라이머/베이스",
    "베이스": "프라이머/베이스",
    "쿠션": "쿠션",
    "파운데이션": "파운데이션",
    "BB": "BB/CC",
    "CC": "BB/CC",
    "하이라이터": "하이라이터",
    # 헤어
    "염색": "염색/다운펌",
    "다운펌": "염색/다운펌",
    # 클렌징
    "클렌징밤": "클렌징밤",
    "클렌징오일": "클렌징오일",
    "클렌징폼": "클렌징폼/젤",
    "폼클렌저": "클렌징폼/젤",
    "젤클렌저": "클렌징폼/젤",
    "클렌징워터": "클렌징워터",
    "클렌징밀크": "클렌징밀크/크림",
    "밀크클렌저": "클렌징밀크/크림",
    "클렌징크림": "클렌징밀크/크림",
    "클렌징 비누": "클렌징 비누",
    "팩클렌저": "팩클렌저",
    # 마스크/팩 세부
    "워시오프팩": "워시오프팩",
    "필오프팩": "필오프팩",
    "슬리핑팩": "슬리핑팩",
    "모델링팩": "모델링팩",
    "시트팩": "시트팩",
    # 스킨케어
    "크림": "크림",
    "아이크림": "아이크림",
    "에센스": "에센스/세럼/앰플",
    "세럼": "에센스/세럼/앰플",
    "앰플": "에센스/세럼/앰플",
    "스킨": "스킨/토너",
    "토너": "스킨/토너",
    "로션": "로션",
    "올인원": "올인원",
    "미스트": "미스트/픽서",
    "페이스오일": "페이스오일",
    # 선케어
    "선스틱": "선스틱",
    "선크림": "선크림"
}

MASK_PACK_KEYWORDS = ["팩", "마스크", "마스크팩"]
SPECIFIC_PACKS = ["워시오프팩", "필오프팩", "슬리핑팩", "모델링팩", "시트팩"]

# ========================================
# 1️⃣ 시나리오 1 프롬프트
# ========================================
scenario1_prompt = ChatPromptTemplate.from_template("""
당신은 친절한 뷰티 어시스턴트입니다.
사용자의 질문에 대해 아래 '참고 제품 정보'를 바탕으로
질문에 가장 적합한 제품 **1개만 선택**하고,
제품의 rag_text를 자연스럽게 풀어서 특징과 장점을 설명하세요.
그 외 정보(product_name, brand, price_krw, category, danger_ingredients)는 
그대로 출력하며, 제공된 정보 외 내용은 절대 추가하지 마세요.

[질문]
{question}

[참고 제품 정보]
{context}

[출력 예시]
제품명: ...
브랜드: ...
가격: ...
카테고리: ...
특징 및 장점: ...
주의 성분: ...
""")

# ========================================
# 2️⃣ 카테고리 필터 추출 함수 (정규식 기반 개선)
# ========================================
def extract_category_from_question(question: str) -> dict | None:
    question_lower = question.lower()
    
    # 1️⃣ 구체적 팩 종류 먼저 체크
    for specific_pack in SPECIFIC_PACKS:
        pattern = re.compile(rf"\b{re.escape(specific_pack.lower())}\b")
        if pattern.search(question_lower):
            filter_dict = {"category": {"$eq": specific_pack}}
            print(f"[카테고리 필터 적용] 구체적 팩 종류 → $eq 필터: {filter_dict}")
            return filter_dict
    
    # 2️⃣ 일반 키워드 (마스크/팩 등)
    for keyword in MASK_PACK_KEYWORDS:
        pattern = re.compile(rf"\b{re.escape(keyword.lower())}\b")
        if pattern.search(question_lower):
            filter_dict = {"category": {"$in": SPECIFIC_PACKS}}
            print(f"[카테고리 필터 적용] 일반 키워드 → $in 필터: {filter_dict}")
            return filter_dict
    
    # 3️⃣ 그 외 일반 카테고리
    for keyword, mapped_cat in sorted(CATEGORY_LIST.items(), key=lambda x: -len(x[0])):
        pattern = re.compile(rf"\b{re.escape(keyword.lower())}\b")
        if pattern.search(question_lower):
            filter_dict = {"category": {"$eq": mapped_cat}}
            print(f"[카테고리 필터 적용] 일반 카테고리 → $eq 필터: {filter_dict}")
            return filter_dict
    
    print("[카테고리 필터] 카테고리 없음 → 필터 미적용")
    return None

# ========================================
# 3️⃣ MariaDB에서 제품 상세 정보 조회
# ========================================
def get_product_details_from_mariadb(
    pids: list[str],
    columns: list[str] = None
) -> str:
    if not pids:
        return "조회된 제품이 없습니다."
    
    if columns is None:
        columns = [
            "product_name",
            "brand",
            "price_krw",
            "category",
            "rag_text",
            "danger_ingredients"
        ]
    
    columns_str = ", ".join(columns)
    placeholders = ", ".join([f":pid{i}" for i in range(len(pids))])
    
    query_str = f"""
        SELECT {columns_str}
        FROM product_data_chain
        WHERE pid IN ({placeholders})
        ORDER BY FIELD(pid, {placeholders})
    """
    
    params = {f"pid{i}": pid for i, pid in enumerate(pids)}
    
    try:
        with db_engine.connect() as conn:
            result = conn.execute(text(query_str), params)
            rows = result.mappings().all()
            if not rows:
                return "조회된 제품이 없습니다."
            
            products_info = []
            for row in rows:
                product_dict = dict(row)
                product_str = "\n".join([
                    f"{col}: {product_dict.get(col, 'N/A')}"
                    for col in columns
                ])
                products_info.append(product_str)
            
            return "\n\n".join(products_info)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return "제품 조회 중 오류가 발생했습니다."

# ========================================
# 4️⃣ Pinecone + MariaDB 통합 검색
# ========================================
def retrieve_product_candidates_by_id(question: str, top_k: int = 3) -> str:
    try:
        # 1️⃣ 질의 임베딩 생성
        query_vector = embeddings_model.embed_query(question)

        # 2️⃣ 카테고리 필터 추출
        filter_dict = extract_category_from_question(question)

        # 3️⃣ Pinecone 벡터 검색
        query_args = {
            "vector": query_vector,
            "top_k": top_k,
            "include_metadata": False,
            "include_values": False
        }
        if filter_dict:
            query_args["filter"] = filter_dict
        
        res = product_pinecone_index.query(**query_args)

        # 4️⃣ PID 추출 및 중복 제거
        pids = [match["id"] for match in res.get("matches", []) if "id" in match]
        pids = list(dict.fromkeys(pids))
        if not pids:
            return "조회된 제품이 없습니다."

        # 5️⃣ MariaDB에서 상세 정보 조회
        details = get_product_details_from_mariadb(
            pids,
            columns=[
                "product_name",
                "brand",
                "price_krw",
                "category",
                "rag_text",
                "danger_ingredients"
            ]
        )
        return details
    except Exception as e:
        import traceback
        traceback.print_exc()
        return "제품 검색 중 오류가 발생했습니다."

# ========================================
# 5️⃣ 시나리오 1 체인 정의
# ========================================
scenario1_chain = (
    {
        "context": RunnableLambda(lambda q: retrieve_product_candidates_by_id(q, top_k=3)),
        "question": RunnablePassthrough()
    }
    | scenario1_prompt
    | llm
    | StrOutputParser()
)

print("✅ 시나리오 1 체인 로드 완료 (MariaDB + Pinecone, 카테고리 필터 포함, 마스크팩 필터 개선)")
