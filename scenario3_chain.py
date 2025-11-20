from db_connector import (
    llm,
    embeddings_model,
    product_pinecone_index,  # ✅ db_connector에서 직접 가져오기
    get_product_details_from_rdb
)
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# -------------------------------
# 시나리오 3 프롬프트
# -------------------------------
scenario3_prompt = ChatPromptTemplate.from_template(
    """당신은 사용자의 질문 의도를 파악하여 제품을 비교/분석하는 친절한 뷰티 어시스턴트입니다.
제공된 '참고 제품 정보'를 바탕으로 사용자의 '질문'에 대해 명확하게 비교하여 답변해 주세요.

[질문]
{question}

[참고 제품 정보]
{context}

[답변 작성 가이드라인]
1.  **제품 식별**: 비교 대상 제품의 'brand'와 'product_name'을 명확히 언급합니다.
2.  **핵심 기능 비교 (rag_text 활용)**: 'rag_text'에 요약된 내용을 바탕으로 두 제품의 주요 기능, 성분, 또는 사용자 리뷰 기반 장단점의 **핵심적인 차이점**을 비교 설명합니다.
3.  **가격 비교 (price_krw 활용)**: 'price_krw'를 바탕으로 두 제품의 가격을 비교하고, 어떤 제품이 얼마큼 더 저렴한지 또는 비싼지 명시합니다.
4.  **종합 요약**: 위의 비교 내용을 바탕으로, 사용자의 [질문] 의도에 맞춰 어떤 제품이 더 적합할지 간결하게 요약합니다.
5.  **어조**: 항상 친절하고 이해하기 쉬운 말투를 사용합니다.
"""
)

# -------------------------------
# RAG 검색 로직 (제품 비교, 벡터 기반)
# -------------------------------
def retrieve_product_candidates_for_comparison(question: str, top_k: int = 2):
    """
    1. 사용자 질의를 임베딩
    2. 벡터 DB 검색으로 top_k 제품 후보 추출
    3. RDB에서 필요한 컬럼 조회 후 반환
    """
    columns = ["product_name", "brand", "price_krw", "category", "rag_text"]

    # 질의 임베딩
    query_vector = embeddings_model.embed_query(question)

    # Pinecone 벡터 검색
    res = product_pinecone_index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=False  # metadata는 RDB에서 조회
    )

    # 검색된 제품 ID 추출
    product_ids = [match["id"] for match in res.get("matches", []) if "id" in match]

    # RDB 조회
    return get_product_details_from_rdb(product_ids, columns=columns)

# -------------------------------
# 시나리오 3 체인 구성
# -------------------------------
scenario3_chain = (
    {
        "context": RunnableLambda(lambda question: retrieve_product_candidates_for_comparison(question, top_k=2)),
        "question": RunnablePassthrough()
    }
    | scenario3_prompt
    | llm
    | StrOutputParser()
)

print("✅ 시나리오 3 체인 로드 완료")
