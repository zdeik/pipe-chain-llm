from db_connector import llm  # 공용 LLM만 필요
from scenario1_chain import scenario1_chain  # 상품추천 시나리오
from scenario2_chain import scenario2_chain  # 성분추천 시나리오
from scenario3_chain import scenario3_chain  # 제품비교 시나리오
from scenario4_chain import scenario4_chain  # 성분 정보 안내 시나리오


# -------------------------------
# 1️⃣ LLM 판단 기반 라우터 함수
# -------------------------------
def llm_based_router(query: str) -> str:
    """
    1. 질문을 LLM에게 전달하여 시나리오 판단
    2. 판단 결과에 따라 각 시나리오 체인을 호출
    """
    prompt = f"""
    사용자가 질문을 했습니다. 질문의 목적이 무엇인지 판단해 주세요.
    가능한 시나리오: 
    1. 상품추천 (제품 추천 요청)
    2. 성분추천 (성분 관련 질문)
    3. 제품비교: 두 개 이상의 구체적인 제품 이름을 언급하며 차이점, 가격, 성능 등을 비교합니다.
    (예: "A토너랑 B토너 뭐가 달라?", "A선크림 B선크림 중에 뭐가 더 저렴해?")
    4. 성분정보: 특정 성분의 안전성, 알러지 가능성, 주의사항 등 정보를 안내하는 질문
    5. 기타

    질문: "{query}"

    출력 형식: 시나리오 이름 한 단어 (상품추천 / 성분추천 / 제품비교 / 성분정보  / 기타)
    """

    # 1️⃣ 시나리오 판단
    try:
        scenario_decision = llm.invoke(prompt).content.strip()
        print(f"[Router] LLM 판단 결과: {scenario_decision}")
    except Exception as e:
        print(f"[Router 오류] LLM 판단 중 오류 발생: {e}")
        return "시나리오 판단 중 오류가 발생했습니다."

    # 2️⃣ 시나리오 분기
    try:
        decision = scenario_decision.replace(" ", "").lower()

        if "상품추천" in decision:
            print("[Router] → 시나리오 1: 상품추천 체인 실행 시작...")
            response = scenario1_chain.invoke(query)

        elif "성분추천" in decision:
            print("[Router] → 시나리오 2: 성분추천 체인 실행 시작...")
            response = scenario2_chain.invoke(query)

        elif "제품비교" in decision:
            print("[Router] → 시나리오 3: 제품비교 체인 실행 시작...")
            response = scenario3_chain.invoke(query)
            
        elif "성분정보" in decision:
            print("[Router] → 시나리오 4: 성분 정보 안내 체인 실행 시작...")
            response = scenario4_chain.invoke(query)

        else:
            print("[Router] → 시나리오 미매칭: 기타 질문 처리")
            response = "죄송합니다. 현재는 상품추천, 성분추천, 제품비교 질문만 처리 가능합니다."

        print("\n[Final Response]\n" + response)
        return response

    except Exception as e:
        print(f"[Router 오류] 체인 실행 중 오류 발생: {e}")
        return "답변 생성 중 오류가 발생했습니다."


# -------------------------------
# 2️⃣ 테스트 실행
# -------------------------------
if __name__ == "__main__":
    test_queries = [
        # "민감성 피부에 좋은 선크림 추천해줘",   # → 시나리오 1 (상품추천)
        # "피부 장벽 강화에 좋은 성분 알려줘",   # → 시나리오 2 (성분추천)
        "닥터지 선크림과 라운드랩 선크림 중 어떤 게 더 저렴해?",  # → 시나리오 3 (제품비교)
        # "부틸렌글라이콜 성분 안전한가?",       # → 시나리오 4 (성분정보)
        # "오늘 날씨 알려줘"                    # → 기타 시나리오
    ]

    for q in test_queries:
        print("\n" + "=" * 60)
        llm_based_router(q)
