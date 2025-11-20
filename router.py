import json
import re
from db_connector import llm  # 공용 LLM
from scenario1_chain import scenario1_chain  # 1. 효능/피부타입 기반 추천
from chain2 import chain2 # 2. 성분명 기반 제품 추천
from scenario3_chain import scenario3_chain  # 3. 제품명 설명
from scenario4_chain import scenario4_chain  # 4. 가격/브랜드 기반 추천

# -------------------------------
# 1️⃣ (개선) LLM JSON 기반 라우터 함수
# -------------------------------

def clean_json_output(llm_output: str) -> str:
    """
    LLM의 출력에서 마크다운 코드 블록(```json ... ```)이나 
    앞뒤의 불필요한 공백을 제거하여 순수한 JSON 문자열만 추출합니다.
    """
    # 마크다운 코드 블록 제거 (json 태그 포함)
    match = re.search(r'```(json)?\s*(\{.*?\})\s*```', llm_output, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(2)
    
    # JSON 객체가 시작하는 첫 '{'를 찾아 반환
    first_brace = llm_output.find('{')
    if first_brace != -1:
        # JSON 객체가 끝나는 마지막 '}'를 찾음
        last_brace = llm_output.rfind('}')
        if last_brace != -1 and last_brace > first_brace:
            return llm_output[first_brace:last_brace+1]
            
    # 위 패턴에 맞지 않으면 원본 반환 (오류 유발 가능성 있음)
    return llm_output.strip()

def llm_based_router_v2(query: str) -> str:
    """
    1. 질문을 LLM에게 전달하여 시나리오 판단 및 핵심 정보(entity) 추출
    2. LLM이 JSON 형식으로 시나리오와 entity를 반환
    3. 판단 결과에 따라 각 시나리오 체인을 '선별된 입력값'으로 호출
    """
    
    prompt = f"""
    사용자의 질문을 분석하여 어떤 시나리오에 해당하는지 결정하고, 
    시나리오 실행에 필요한 핵심 정보를 질문에서 추출해 주세요.

    [시나리오 목록]
    1. "efficacy_recommend": 
       - 설명: 효능(예: 보습, 미백, 진정), 피부 타입(예: 민감성, 건성), 
             특정 조건(예: 여드름성)을 기반으로 제품을 추천합니다.
       - 추출할 정보(entity): 없음 (null)
       - 예시: "민감성 피부에 좋은 수분크림 추천해줘", "미백 기능 있는 앰플 찾아줘"

    2. "ingredient_recommend":
       - 설명: 특정 '성분명'을 기반으로 해당 성분이 포함된 제품을 추천합니다.
       - 추출할 정보(entity): 사용자가 언급한 '성분명' (예: "콜라겐", "레티놀")
       - 예시: "콜라겐 들어간 크림 있어?", "레티놀 0.1% 함유된 세럼 추천"

    3. "product_description":
       - 설명: 사용자가 언급한 특정 '제품명'에 대한 상세 정보(효능, 성분, 가격 등)를 설명합니다.
       - 추출할 정보(entity): 사용자가 언급한 '제품명' (예: "닥터지 레드 블레미쉬 크림")
       - 예시: "닥터지 레드 블레미쉬 크림 어때?", "라운드랩 자작나무 선크림 성분 알려줘"

    4. "filter_recommend":
       - 설명: 가격대, 특정 브랜드, 비건 인증 등 기타 필터 조건을 기반으로 제품을 추천합니다.
       - 추출할 정보(entity): 없음 (null)
       - 예시: "3만원 이하 비건 선크림 추천해줘", "이니스프리 제품 중에 수분크림 뭐 있어?"
           
    5. "other":
       - 설명: 위 4가지 시나리오에 해당하지 않는 일반 대화 또는 기타 질문입니다.
       - 추출할 정보(entity): 없음 (null)
       - 예시: "오늘 날씨 어때?", "화장품 유통기한 확인하는 법"

    [출력 형식]
    반드시 다음 JSON 형식을 따라야 합니다:
    {{
      "scenario": "[시나리오 목록 중 하나의 ID]",
      "entity": "[추출한 정보(성분명/제품명) 또는 null]"
    }}

    [사용자 질문]
    "{query}"
    """

    # 1️⃣ 시나리오 판단 및 정보 추출
    try:
        raw_output = llm.invoke(prompt).content
        print(f"[Router] LLM 원본 출력:\n{raw_output}")
        
        cleaned_output = clean_json_output(raw_output)
        decision = json.loads(cleaned_output)
        
        scenario = decision.get("scenario")
        entity = decision.get("entity")
        
        print(f"[Router] LLM 판단 결과: scenario={scenario}, entity={entity}")
        
    except json.JSONDecodeError:
        print(f"[Router 오류] LLM의 JSON 응답 파싱 실패: {raw_output}")
        return "질문의 의도를 파악하는 중 오류가 발생했습니다. (JSON 파싱 실패)"
    except Exception as e:
        print(f"[Router 오류] LLM 판단 중 오류 발생: {e}")
        return "시나리오 판단 중 오류가 발생했습니다."

    # 2️⃣ 시나리오 분기
    try:
        if scenario == "efficacy_recommend":
            print("[Router] → 시나리오 1 (효능/타입 추천) 실행...")
            # 1번 체인은 전체 query가 필요
            response = scenario1_chain.invoke(query)

        elif scenario == "ingredient_recommend":
            if not entity:
                print("[Router 오류] 성분 추천 시나리오이나, 성분명(entity)이 추출되지 않았습니다.")
                return "어떤 성분에 대해 찾아드릴까요? 성분명을 다시 말씀해 주세요."
            
            # --- [수정된 부분] ---
            # 2번 체인은 카테고리 추출을 위한 원본 'query'와
            # 성분 검색을 위한 'entity'를 딕셔너리로 전달합니다.
            input_data = {
                "question": query,
                "entity": entity
            }
            print(f"[Router] → 시나리오 2 (성분 기반 추천) 실행... (입력: {input_data})")
            response = chain2.invoke(input_data)
            # --- [수정 완료] ---

        elif scenario == "product_description":
            if not entity:
                print("[Router 오류] 제품 설명 시나리오이나, 제품명(entity)이 추출되지 않았습니다.")
                return "어떤 제품에 대해 설명해 드릴까요? 제품명을 다시 말씀해 주세요."
            print(f"[Router] → 시나리오 3 (제품명 설명) 실행... (입력: {entity})")
            # 3번 체인은 추출된 제품명(entity)만 필요
            response = scenario3_chain.invoke(entity)
            
        elif scenario == "filter_recommend":
            print("[Router] → 시나리오 4 (가격/브랜드 추천) 실행...")
            # 4번 체인은 전체 query가 필요 (체인 내부에서 가격/브랜드 파싱)
            response = scenario4_chain.invoke(query)

        elif scenario == "other":
            print("[Router] → 시나리오 미매칭: 기타 질문 처리")
            response = "죄송합니다. 현재는 화장품 추천 및 정보 안내만 가능합니다."
        
        else:
            print(f"[Router 오류] 알 수 없는 시나리오: {scenario}")
            response = "질문의 의도를 파악하지 못했습니다."

        print("\n[Final Response]\n" + response)
        return response

    except Exception as e:
        print(f"[Router 오류] 체인 실행 중 오류 발생: {e}")
        return f"답변 생성 중 오류가 발생했습니다. (시나리오: {scenario})"


# -------------------------------
# 2️⃣ 테스트 실행
# -------------------------------
if __name__ == "__main__":
    
    # 다이어그램 기반의 시나리오 테스트
    test_queries = [
        # 1. 효능/피부타입 추천 (→ scenario1_chain.invoke(query)) 벡터 db 필터링
        # "민감성 피부에 좋은 필오프팩 추천해줘",
        # "민감성 피부에 좋은 마스크팩 추천해줘",
        # "민감성 피부에 좋은 팩 추천해줘",
        # "민감성 피부에 좋은 슬리핑팩 추천해줘",
        
        # 2. 성분명 기반 제품 추천 (→ chain2.invoke({"question": ..., "entity": ...})) RDB 필터링
        # "흑색산화 성분이 들어간 제품을 찾아줘",
        # "히알루론산이 들어간 크림을 알려줘", # 성분 + 카테고리 키워드 모두 포함 (RDB 검색 시 카테고리 필터 적용)
        
        # "히알루론산 들어간 제품 알려줘", # 성분만 있는 경우 (카테고리 필터 없음)
        # "아데노신 들어간 선스틱 추천해줘", # RDB 검색 결과 없음 → Vector DB 후보 검색 + LLM 선택
        # "존재하지 않는 성분 XXX 포함 제품" # 성분 후보도 없어서 최종 결과 없음
        
        
        # 3. 제품명 제시 (→ scenario3_chain.invoke("닥터지 레드 블레미쉬 크림")) 벡터 db 필터링
        # "닥터지 레드 블레미쉬 크림 어때?",
        
        # 4. 가격/브랜드 기반 추천 (→ scenario4_chain.invoke(query)) rdb 필터링
        # "3만원 이하 비건 브랜드 선크림 추천",
        
        # 5. 기타 (→ other)
        
        # "오늘 날씨 알려줘"
    ]

    for q in test_queries:
        print("\n" + "=" * 60)
        print(f"❓ 사용자 질문: {q}")
        print("-" * 60)
        llm_based_router_v2(q)
        print("=" * 60)