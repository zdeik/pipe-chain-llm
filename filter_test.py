# # filter_test.py
# import os, argparse, textwrap
# from typing import Dict, Any, List
# from dotenv import load_dotenv
# from openai import OpenAI
# from pinecone import Pinecone

# load_dotenv()

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
# INDEX_NAME = os.getenv("PINECONE_INDEX", "product-full-index")

# client = OpenAI(api_key=OPENAI_API_KEY)
# pc = Pinecone(api_key=PINECONE_API_KEY)
# index = pc.Index(INDEX_NAME)

# def embed_query(q: str) -> List[float]:
#     # text-embedding-3-large (dim=3072)
#     resp = client.embeddings.create(model="text-embedding-3-large", input=[q])
#     return resp.data[0].embedding

# def build_filter(args) -> Dict[str, Any]:
#     f: Dict[str, Any] = {}

#     if args.category:
#         f["category"] = {"$eq": args.category}

#     if args.brand:
#         f["brand"] = {"$eq": args.brand}

#     if args.include_ingredients:
#         # ingredients에 포함되어야 할 성분 (하나라도 매치되면 OK)
#         f["ingredients"] = {"$in": args.include_ingredients}

#     if args.exclude_ingredients:
#         # ingredients에 포함되면 안 되는 성분
#         f.setdefault("$and", [])
#         f["$and"].append({"ingredients": {"$nin": args.exclude_ingredients}})

#     return f or None

# def pretty_print(matches: List[Dict[str, Any]]):
#     if not matches:
#         print("⚠️ No results.")
#         return
#     for i, m in enumerate(matches, 1):
#         md = m.get("metadata", {})
#         score = m.get("score", None)
#         print(f"\n[{i}] score={score:.4f}" if score is not None else f"\n[{i}]")
#         print(f"  product_name : {md.get('product_name')}")
#         print(f"  brand        : {md.get('brand')}")
#         print(f"  category     : {md.get('category')}")
#         ing = md.get("ingredients", [])
#         if isinstance(ing, list):
#             ing_str = ", ".join(ing)
#         else:
#             ing_str = str(ing)
#         print(f"  ingredients  : {ing_str}")
#         excerpt = (md.get("content") or "")[:200]
#         print("  content     : " + textwrap.shorten(excerpt, width=180, placeholder="…"))

# def main():
#     parser = argparse.ArgumentParser(description="Pinecone metadata filter test")
#     parser.add_argument("--query", required=True, help="사용자 질의 문장")
#     parser.add_argument("--top_k", type=int, default=3)  # 🔹 기본 출력 개수 3개로 변경
#     parser.add_argument("--category", help="메타 필터: category == 값")
#     parser.add_argument("--brand", help="메타 필터: brand == 값")
#     parser.add_argument("--include_ingredients", nargs="*", help="메타 필터: ingredients $in [...]", default=None)
#     parser.add_argument("--exclude_ingredients", nargs="*", help="메타 필터: ingredients $nin [...]", default=None)
#     args = parser.parse_args()

#     # 1) 임베딩
#     q_emb = embed_query(args.query)

#     # 2) 필터 구성
#     pine_filter = build_filter(args)
#     print("🔎 Query:", args.query)
#     print("🧰 Filter:", pine_filter)

#     # 3) Pinecone 검색
#     res = index.query(
#         vector=q_emb,
#         top_k=args.top_k,       # 🔹 top_k 값 (기본 3)
#         include_metadata=True,
#         filter=pine_filter
#     )

#     # 4) 결과 출력
#     matches = res.get("matches", [])
#     print(f"\n✅ Retrieved: {len(matches)}")
#     pretty_print(matches)

# if __name__ == "__main__":
#     main()


# filter_test.py
import os, argparse, textwrap, json
from typing import Dict, Any, List
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX", "product-full-index")
INGREDIENT_NAME_INDEX = os.getenv("INGREDIENT_NAME_INDEX", "ingredients-name")

client = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)
ingredient_name_index = pc.Index(INGREDIENT_NAME_INDEX)

# -------------------------------
# Embedding
# -------------------------------
def embed_query(q: str) -> List[float]:
    resp = client.embeddings.create(model="text-embedding-3-large", input=[q])
    return resp.data[0].embedding

def embed_texts(texts: List[str]) -> List[List[float]]:
    resp = client.embeddings.create(model="text-embedding-3-large", input=texts)
    return [d.embedding for d in resp.data]

# -------------------------------
# LLM: 질의에서 성분 키워드 후보 추출
# -------------------------------
ING_EXTRACT_SYSTEM = (
    "너는 화장품 성분 전문가다. 사용자 질의에서 '화장품 성분으로 보이는 단어'만 추출해라. "
    "제품명/브랜드/카테고리/효능/사용감 단어는 제외한다. "
    "출력은 반드시 JSON 하나만, 키는 ingredients 하나만 사용한다. 예: {\"ingredients\": [\"판테놀\",\"병풀\"]}"
)

def extract_ingredient_keywords_from_query(query: str) -> List[str]:
    try:
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": ING_EXTRACT_SYSTEM},
                {"role": "user", "content": f"질의: {query}\nJSON만 출력해."}
            ],
            temperature=0
        )
        content = r.choices[0].message.content.strip()
        # 코드블록 대응
        if content.startswith("```"):
            content = content.strip("`")
            content = content.split("\n", 1)[-1]
            if content.endswith("```"):
                content = content[:-3]
        data = json.loads(content)
        items = data.get("ingredients", [])
        return [s.strip() for s in items if isinstance(s, str) and s.strip()]
    except Exception:
        return []

# -------------------------------
# 성분명 인덱스 검색 → 1개 확정 (ingredient_name 메타 필드 사용)
# -------------------------------
def pick_canonical_ingredients(
    keywords: List[str],
    top_k: int = 5,
    min_score: float = 0.75,
    debug: bool = False,
    strict: bool = True,
) -> List[str]:
    confirmed: List[str] = []
    for kw in keywords:
        if not kw:
            continue
        kw_emb = embed_query(kw)
        res = ingredient_name_index.query(
            vector=kw_emb,
            top_k=top_k,
            include_metadata=True
        )
        matches = res.get("matches", []) or []
        if not matches:
            if debug:
                print(f"[auto-ing] '{kw}' => no hits")
            continue

        best = max(matches, key=lambda m: m.get("score", 0.0))
        score = float(best.get("score", 0.0))
        md = best.get("metadata", {}) or {}
        name = md.get("ingredient_name")  # 🔸 메타 키 고정

        if debug:
            print(f"[auto-ing] '{kw}' => best='{name}' score={score:.3f}")

        if (not name and strict) or score < min_score:
            continue

        confirmed.append(str(name))

    # 중복 제거(순서 보존)
    seen = set(); out=[]
    for c in confirmed:
        if c not in seen:
            seen.add(c); out.append(c)
    return out

# -------------------------------
# Pinecone filter 구성
# -------------------------------
def build_filter(args) -> Dict[str, Any]:
    f: Dict[str, Any] = {}

    if args.category:
        f["category"] = {"$eq": args.category}

    if args.brand:
        f["brand"] = {"$eq": args.brand}

    if args.include_ingredients:
        # 리스트 타입 메타에 대해 하나라도 포함(OR)
        f["ingredients"] = {"$in": args.include_ingredients}

    if args.exclude_ingredients:
        # 리스트 타입 메타에 대해 하나라도 있으면 제외
        f.setdefault("$and", [])
        f["$and"].append({"ingredients": {"$nin": args.exclude_ingredients}})

    return f or None

# -------------------------------
# 출력
# -------------------------------
def pretty_print(matches: List[Dict[str, Any]]):
    if not matches:
        print("⚠️ No results.")
        return
    for i, m in enumerate(matches, 1):
        md = m.get("metadata", {})
        score = m.get("score", None)
        print(f"\n[{i}] score={score:.4f}" if score is not None else f"\n[{i}]")
        print(f"  product_name : {md.get('product_name')}")
        print(f"  brand        : {md.get('brand')}")
        print(f"  category     : {md.get('category')}")
        ing = md.get("ingredients", [])
        ing_str = ", ".join(ing) if isinstance(ing, list) else str(ing)
        print(f"  ingredients  : {ing_str}")
        excerpt = (md.get("content") or "")[:200]
        print("  content     : " + textwrap.shorten(excerpt, width=180, placeholder="…"))

# -------------------------------
# main
# -------------------------------
def main():
    parser = argparse.ArgumentParser(description="Pinecone metadata filter test (+ auto ingredients via LLM + ingredients-name index)")
    parser.add_argument("--query", required=True, help="사용자 질의 문장")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--category", help="메타 필터: category == 값")
    parser.add_argument("--brand", help="메타 필터: brand == 값")
    parser.add_argument("--include_ingredients", nargs="*", help="메타 필터: ingredients $in [...]", default=None)
    parser.add_argument("--exclude_ingredients", nargs="*", help="메타 필터: ingredients $nin [...]", default=None)

    # 자동 성분 확정 옵션
    parser.add_argument("--auto_ingredients", action="store_true", help="LLM+성분명 인덱스로 성분명을 자동 확정해 include 필터로 사용")
    parser.add_argument("--auto_k", type=int, default=5, help="성분 인덱스 검색 top_k")
    parser.add_argument("--auto_min_score", type=float, default=0.75, help="성분 확정 최소 유사도 점수")
    parser.add_argument("--auto_debug", action="store_true", help="자동 추출/확정 디버그 로그")

    args = parser.parse_args()

    # 1) 쿼리 임베딩
    q_emb = embed_query(args.query)

    # 2) (옵션) LLM으로 성분 키워드 추출 → 성분명 인덱스에서 확정
    auto_final_ings: List[str] = []
    if args.auto_ingredients:
        extracted = extract_ingredient_keywords_from_query(args.query)
        if args.auto_debug:
            print(f"[auto-ing] extracted from query: {extracted}")

        if extracted:
            auto_final_ings = pick_canonical_ingredients(
                extracted,
                top_k=args.auto_k,
                min_score=args.auto_min_score,
                debug=args.auto_debug,
                strict=True
            )
        if args.auto_debug:
            print(f"[auto-ing] confirmed ingredients: {auto_final_ings}")

    # 3) 최종 include/exclude 합성 (수동이 우선, 없으면 자동)
    include_ings = args.include_ingredients or (auto_final_ings if auto_final_ings else None)
    exclude_ings = args.exclude_ingredients

    # 4) 필터 구성
    class _Args: pass
    patched = _Args()
    patched.category = args.category
    patched.brand = args.brand
    patched.include_ingredients = include_ings
    patched.exclude_ingredients = exclude_ings

    pine_filter = build_filter(patched)
    print("🔎 Query:", args.query)
    if args.auto_ingredients:
        print("🧠 Auto-ingredients:", auto_final_ings)
    print("🧰 Filter:", pine_filter)

    # 5) Pinecone 검색
    res = index.query(
        vector=q_emb,
        top_k=args.top_k,
        include_metadata=True,
        filter=pine_filter
    )

    # 6) 결과 출력
    matches = res.get("matches", [])
    print(f"\n✅ Retrieved: {len(matches)}")
    pretty_print(matches)

if __name__ == "__main__":
    main()
