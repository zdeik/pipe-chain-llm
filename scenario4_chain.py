from db_connector import (
    llm,
    embeddings_model,
    ingredient_pinecone_index,
    get_ingredient_info_from_rdb
)
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# -------------------------------
# 시나리오 4 프롬프트
# -------------------------------
scenario4_prompt = ChatPromptTemplate.from_template(
    """당신은 친절한 뷰티 어시스턴트입니다.
사용자가 입력한 성분의 안전성과 알러지 가능성 여부를 안내하세요.
아래 '참고 성분 정보'를 바탕으로만 설명합니다. 
주어진 데이터 이외의 정보는 사용하지 마세요.

[질문]
{question}

[참고 성분 정보]
{context}

[지시 사항]
- 참고 성분 중 질문과 가장 관련 있는 **성분 1개만 선택**
- 다른 후보 성분은 언급하지 않음
- 답변은 항상 아래 양식을 준수:
  성분명:
  설명: (2~3문장 내로 안전성, 알러지 가능성, 주의사항, 사용 팁 포함)
  안전등급: (caution_grade 값이 없으면 '등급없음')

[답변]
"""
)

# -------------------------------
# RAG 검색 로직
# -------------------------------
def retrieve_ingredient_candidates_by_id_scenario4(question: str, top_k: int = 3):
    # 질의 임베딩 생성
    query_vector = embeddings_model.embed_query(question)

    # Pinecone 인덱스 쿼리
    res = ingredient_pinecone_index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=False
    )

    # 중복 제거 + 안전한 id 추출
    ingredient_ids = list({match["id"] for match in res.get("matches", []) if "id" in match})

    # RDB에서 성분 상세 정보 조회 (딕셔너리 리스트)
    return get_ingredient_info_from_rdb(ingredient_ids)

# -------------------------------
# 시나리오 4 체인 구성
# -------------------------------
scenario4_chain = (
    {
        "context": RunnableLambda(lambda question: retrieve_ingredient_candidates_by_id_scenario4(question, top_k=3)),
        "question": RunnablePassthrough()
    }
    | scenario4_prompt
    | llm
    | StrOutputParser()
)

print("✅ 시나리오 4 체인 로드 완료")
