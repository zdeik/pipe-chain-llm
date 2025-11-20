import pinecone
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain import hub
from langchain.agents import create_openai_tools_agent, AgentExecutor
from typing import Optional, Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# --- 1. DB 및 LLM 연결 (db_connector.py 등에서 가져오기) ---
try:
    # 이 부분은 사용자의 환경에 맞게 수정해야 합니다.
    from db_connector import pinecone_client, embeddings_model
    
    # 에이전트의 '두뇌' 역할을 할 LLM (도구 사용 추론이 가능한 모델 권장)
    llm = ChatOpenAI(model="gpt-4o", temperature=0) 
    
    # Pinecone 인덱스 연결
    INDEX_NAME = "product-full-index"
    index = pinecone_client.Index(INDEX_NAME)
    print(f"✅ Pinecone 인덱스 '{INDEX_NAME}' 및 LLM 연결 성공.")

except ImportError:
    print("!!! 'db_connector.py' 파일을 찾을 수 없습니다.")
    print("!!! pinecone_client, embeddings_model, llm을 로드해야 합니다.")
    exit()
except Exception as e:
    print(f"!!! 초기 설정 중 오류 발생: {e}")
    exit()

# --- 2. 스마트 도구(Tool) 정의 ---

# [✨ 추가] 사용자가 제공한 카테고리 마스터 목록
KNOWN_CATEGORY_LIST = [
    "파우더/팩트", "블러셔", "쉐이딩", "메이크업 픽서", "컨실러", 
    "프라이머/베이스", "쿠션", "파운데이션", "BB/CC", "하이라이터", 
    "염색/다운펌", "클렌징밤", "클렌징오일", "클렌징폼/젤", "클렌징워터", 
    "클렌징밀크/크림", "클렌징 비누", "팩클렌저", "워시오프팩", "필오프팩", 
    "슬리핑팩", "모델링팩", "시트팩", "크림", "아이크림", "에센스/세럼/앰플", 
    "스킨/토너", "로션", "올인원", "미스트/픽서", "페이스오일", "선스틱", "선크림"
]

def _build_pinecone_filter(filters: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pinecone 필터 문법으로 변환합니다.
    [수정] '$regex'는 지원되지 않으므로 '$in' 연산자로 변경.
    'category'의 경우, KNOWN_CATEGORY_LIST에서 부분 일치하는 항목을 찾아 '$in'을 사용.
    """
    if not filters:
        return None
    
    filter_conditions = []
    for key, value in filters.items():
        if key == 'category' and isinstance(value, str):
            # [✨ 핵심 수정]
            # '토너' 쿼리가 KNOWN_CATEGORY_LIST에서 '스킨/토너'를 찾도록 함
            matches = [c for c in KNOWN_CATEGORY_LIST if value in c]
            
            if matches:
                # 일치하는 모든 카테고리를 $in으로 검색
                print(f"   [Filter Logic] '{value}' -> {matches} ($in)")
                filter_conditions.append({key: {"$in": matches}})
            else:
                # 목록에 일치하는 것이 없으면, 원래 값으로 $eq 시도 (실패 가능성 있음)
                print(f"   [Filter Logic] '{value}' -> {value} ($eq)")
                filter_conditions.append({key: {"$eq": value}})
        else:
            # 'brand' 등 category가 아닌 키는 $eq (정확히 일치) 사용
            filter_conditions.append({key: {"$eq": value}})
            
    if len(filter_conditions) == 1:
        return filter_conditions[0]
    
    # 두 개 이상의 조건이 있으면 $and로 묶음
    return {"$and": filter_conditions}


@tool
def search_products(query: str, filters: Optional[Dict[str, Any]] = None) -> str:
    """
    화장품 데이터베이스에서 제품을 검색합니다.
    사용자의 핵심 검색어(query)와 특정 조건(filters)을 분리하여 사용해야 합니다.

    Args:
        query (str): "촉촉한 수분크림", "민감성 피부용 토너" 등 사용자의 핵심 검색어.
        filters (Optional[Dict]): 
            검색 결과를 제한할 메타데이터 필터. 
            예: {"brand": "이니스프리"}, {"category": "크림"}, 
            {"brand": "A", "category": "B"} (복수 조건 가능)
    """
    print(f"\n>> 🕵️ [Tool] search_products 호출됨")
    print(f"   Query: {query}")
    print(f"   Filters (Agent): {filters}")

    # [✨ 추가] 최소 유사도 점수 설정 (0.17 같은 관련 없는 결과 걸러내기)
    MIN_SCORE_THRESHOLD = 0.3 

    try:
        # 1. 쿼리 임베딩
        query_embedding = embeddings_model.embed_query(query)

        # 2. Pinecone 필터 문법으로 변환 (수정된 함수 사용)
        pinecone_filter = _build_pinecone_filter(filters)
        print(f"   Filters (Pinecone): {pinecone_filter}")

        # 3. Pinecone 검색 (필터 적용)
        results = index.query(
            vector=query_embedding,
            filter=pinecone_filter, 
            top_k=5, # 5개를 가져와서 점수 기반으로 필터링
            include_metadata=True
        )

        # 4. 결과 포맷팅 (LLM이 읽기 쉽게)
        context = []
        
        # [✨ 추가] 임계값(Threshold) 기반 필터링
        filtered_matches = [
            match for match in results['matches'] 
            if match['score'] >= MIN_SCORE_THRESHOLD
        ]
        
        # 필터링된 결과 중 상위 3개만 선택
        top_3_matches = filtered_matches[:3]

        if not top_3_matches:
            return (f"검색된 상품 정보가 없습니다. "
                    f"(필터 조건이 엄격하거나, 유사도 {MIN_SCORE_THRESHOLD} 이상의 결과가 없습니다.)")

        for match in top_3_matches:
            meta = match.get('metadata', {})
            product_info = (
                f"상품 ID: {match['id']}\n"
                f"상품명: {meta.get('product_name')}\n"
                f"브랜드: {meta.get('brand')}\n"
                f"카테고리: {meta.get('category', 'N/A')}\n" # 카테고리도 출력해 확인
                f"특징 요약(rag_text): {meta.get('rag_text', 'N/A')}\n"
                f"유사도 점수: {match['score']:.4f}"
            )
            context.append(product_info)
        
        return "\n---\n".join(context)

    except Exception as e:
        print(f"!!! [Tool] 검색 중 오류 발생: {e}")
        return f"오류: 상품 검색 중 문제가 발생했습니다. ({e})"

# --- 3. 에이전트 생성 ---

# 3-1. 도구 리스트 정의
tools = [search_products]

# 3-2. 프롬프트 정의 (이스케이프 처리 수정)
SYSTEM_PROMPT = """
당신은 화장품을 전문으로 하는 유용한 AI 어시스턴트입니다.
당신은 사용자의 제품 관련 질문에 답하기 위해 'search_products' 도구를 사용해야 합니다.
당신의 가장 중요한 임무는 사용자의 의도를 'query'와 'filters'로 정확하게 분해(parsing)하는 것입니다.

**[분해 규칙]**
1.  **`filters`**: 사용자의 요청에서 '브랜드', '카테고리'(예: 토너, 크림, 앰플, 클렌징폼 등), '피부 타입'(예: 지성, 건성, 민감성 등)과 같은 명확한 메타데이터 키워드를 식별하여 사용합니다.
2.  **`query`**: `filters`로 식별된 키워드를 **제외한 나머지** 의미적/서술적 요청(예: "촉촉한", "수분감 많은", "트러블 진정용")을 사용합니다.
3.  **[핵심 규칙]**: '이니스프리', '토너'처럼 `filters`에 사용된 단어를 `query` 인수에 **절대** 중복하여 포함시키지 마세요.

**[올바른 예시]**

**예시 1 (실패했던 케이스 교정):**
    * 사용자: "이니스프리 수분감 많은 제품"
    * 당신의 호출: search_products(query="수분감 많은", filters={{"brand": "이니스프리"}})
    * (이전의 잘못된 호출: query='수분')

**예시 2 (실패했던 케이스 교정):**
    * 사용자: "민감성 피부를 위한 순한 토너"
    * 당신의 호출: search_products(query="민감성 피부용 순한 제품", filters={{"category": "토너"}})
    * (이전의 잘못된 호출: query='순한 토너', filters={{"category": "토너"}})

**예시 3 (응용):**
    * 사용자: "지성 피부가 쓸만한 앰플"
    * 당신의 호출: search_products(query="지성 피부용", filters={{"category": "앰플"}})

**예시 4 (필터 없음):**
    * 사용자: "그냥 수분 크림 추천해줘"
    * 당신의 호출: search_products(query="수분 크림", filters=None)
"""

# 새 프롬프트 템플릿 생성
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

# 3-3. 에이전트 생성 (수정된 prompt 사용)
agent = create_openai_tools_agent(llm, tools, prompt)

# 3-4. 에이전트 실행기(Executor) 생성
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

print("\n🚀 (프롬프트 수정됨) 에이전트가 준비되었습니다. 테스트를 시작합니다...")

# --- 4. 에이전트 테스트 ---

print("\n" + "="*50)
print("🧪 테스트 1: 복합 질문 (필터 + 검색어)")
print("   질문: '이니스프리' 브랜드의 수분감 많은 제품 추천해줘")
print("="*50)
response1 = agent_executor.invoke({
    "input": "'이니스프리' 브랜드의 수분감 많은 제품 추천해줘"
})
print(f"\n[최종 답변]: {response1['output']}\n")


print("\n" + "="*50)
print("🧪 테스트 2: 단순 질문 (검색어만)")
print("   질문: 민감성 피부를 위한 순한 토너 있어?")
print("="*50)
response2 = agent_executor.invoke({
    "input": "민감성 피부를 위한 순한 토너 있어?"
})
print(f"\n[최종 답변]: {response2['output']}\n")


print("\n" + "="*50)
print("🧪 테스트 3: 일반 대화 (도구 미사용)")
print("   질문: 안녕? 넌 누구야?")
print("="*50)
response3 = agent_executor.invoke({
    "input": "안녕? 넌 누구야?"
})
print(f"\n[최종 답변]: {response3['output']}\n")