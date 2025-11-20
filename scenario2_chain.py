from db_connector import (
    llm,
    embeddings_model,
    ingredient_pinecone_index,  # ✅ db_connector에서 직접 가져오기
    get_ingredient_info_from_rdb
)
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# -------------------------------
# 시나리오 2 프롬프트
# -------------------------------
scenario2_prompt = ChatPromptTemplate.from_template(
    """당신은 친절한 뷰티 어시스턴트입니다.
사용자의 질문에 대해 아래 '참고 성분 정보'를 바탕으로
사용자의 목적에 가장 적합한 핵심 성분 1개를 추천하고 설명해 주세요.

[질문]
{question}

[참고 성분 정보]
{context}

[답변]
- 질문자의 목적에 맞는 핵심 성분 1개 추천
- 해당 성분의 역할/효과 간략 설명
- 필요 시 주의사항 또는 활용 팁
"""
)

# -------------------------------
# RAG 검색 로직
# -------------------------------
def retrieve_ingredient_candidates_by_id(question: str, top_k: int = 5):
    # 질의 임베딩 생성
    query_vector = embeddings_model.embed_query(question)

    # Pinecone 인덱스 쿼리
    res = ingredient_pinecone_index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=False  # metadata는 RDB에서 가져오므로 불필요
    )

    # 중복 제거 + 안전한 id 추출
    ingredient_ids = list({
        match["id"] for match in res.get("matches", [])
        if "id" in match
    })

    # RDB에서 성분 상세 정보 조회
    return get_ingredient_info_from_rdb(ingredient_ids)

# -------------------------------
# 시나리오 2 체인 구성
# -------------------------------
scenario2_chain = (
    {
        "context": RunnableLambda(lambda question: retrieve_ingredient_candidates_by_id(question, top_k=5)),
        "question": RunnablePassthrough()
    }
    | scenario2_prompt
    | llm
    | StrOutputParser()
)
print("✅ 시나리오 2 체인 로드 완료")