import os
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus
from dotenv import load_dotenv
from typing import List

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from langchain_core.vectorstores import VectorStoreRetriever

# ===============================
# 1️⃣ 환경변수 로드
# ===============================
load_dotenv()
print("[DB Connector] .env 파일 로드 완료")

# ===============================
# 2️⃣ API 키 및 상수 설정
# ===============================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

PRODUCT_INDEX_NAME = "rag-product"
INGREDIENT_INDEX_NAME = "cosmetic-ingredients"
PRODUCT_NAME_INDEX= "product-name"
INGREDIENT_NAME_INDEX = "ingredients-name"
BRAND_NAME_INDEX = "brand-name"
EMBEDDING_MODEL = "text-embedding-3-large"

# ===============================
# 3️⃣ OpenAI 객체 초기화
# ===============================
llm = ChatOpenAI(model="gpt-4o", openai_api_key=OPENAI_API_KEY,)# llm 변동성 옵션 temperature=0.7(기본값)

embeddings_model = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    openai_api_key=OPENAI_API_KEY
)
print("[DB Connector] OpenAI 객체 (llm, embeddings) 초기화 완료")

# ===============================
# 4️⃣ Pinecone 초기화
# ===============================
pinecone_client = Pinecone(api_key=PINECONE_API_KEY)

# (1) 제품 인덱스 (설명용)
product_pinecone_index = pinecone_client.Index(PRODUCT_INDEX_NAME)
product_vectorstore = PineconeVectorStore(
    index_name=PRODUCT_INDEX_NAME,
    embedding=embeddings_model
)
product_retriever: VectorStoreRetriever = product_vectorstore.as_retriever(search_kwargs={"k": 3})

# (2) 성분 인덱스 (설명용)
ingredient_pinecone_index = pinecone_client.Index(INGREDIENT_INDEX_NAME)
ingredient_vectorstore = PineconeVectorStore(
    index_name=INGREDIENT_INDEX_NAME,
    embedding=embeddings_model
)

# (3) 제품명 인덱스
product_name_pinecone_index = pinecone_client.Index(PRODUCT_NAME_INDEX)
product_name_vectorstore = PineconeVectorStore(
    index_name=PRODUCT_NAME_INDEX,
    embedding=embeddings_model
)

# (4) 성분명 인덱스
ingredient_name_pinecone_index = pinecone_client.Index(INGREDIENT_NAME_INDEX)
ingredient_name_vectorstore = PineconeVectorStore(
    index_name=INGREDIENT_NAME_INDEX,
    embedding=embeddings_model
)

# (4) 브랜드명 인덱스
ingredient_name_pinecone_index = pinecone_client.Index(BRAND_NAME_INDEX)
ingredient_name_vectorstore = PineconeVectorStore(
    index_name=BRAND_NAME_INDEX,
    embedding=embeddings_model
)

print(f"[DB Connector] Pinecone 인덱스 연결 완료 ({PRODUCT_INDEX_NAME}, {INGREDIENT_INDEX_NAME}, {PRODUCT_NAME_INDEX}, {INGREDIENT_NAME_INDEX},{BRAND_NAME_INDEX})")

# ===============================
# 5️⃣ MariaDB 연결
# ===============================
DB_DIALECT = os.getenv("DB_DIALECT", "mysql+pymysql")
DB_USER = quote_plus(os.getenv("DB_USER", "root"))
DB_PASSWORD = quote_plus(os.getenv("DB_PASSWORD", "yourpassword"))
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "3306")
DB_NAME = quote_plus(os.getenv("DB_NAME", "cosmetic_db"))

db_engine = create_engine(
    f"{DB_DIALECT}://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4",
    pool_size=5,
    max_overflow=10,
    pool_pre_ping=True,
    future=True
)
print("[DB Connector] MariaDB Engine (Connection Pool) 생성 완료")

# ===============================
# 6️⃣ 헬퍼 함수 - 제품 정보 조회 -체인1,체인3
# ===============================

from typing import List, Optional
from sqlalchemy import text

def get_product_details_from_rdb(
    pids: List[str],
    columns: Optional[List[str]] = None  # 조회할 컬럼 선택 가능
) -> str:
    if not pids:
        return "조회할 제품 ID가 없습니다."

    # 기본 컬럼 지정
    if columns is None or len(columns) == 0:
        columns = ["pid", "product_name", "price_krw", "brand"]

    # 안전하게 컬럼 문자열 생성
    col_str = ", ".join(columns)
    query = text(f"SELECT {col_str} FROM product_data_chain WHERE pid IN :pids;")
    

    try:
        with db_engine.connect() as conn:
            result = conn.execute(query, {"pids": tuple(pids)})
            rows = result.mappings().all()

        if not rows:
            return "관련 제품을 찾지 못했습니다."

        # 조회한 컬럼 기반으로 문자열 생성
        product_infos = []
        for r in rows:
            info_lines = [f"{col}: {r[col]}" for col in columns if col in r]
            product_infos.append("- " + "\n  ".join(info_lines))

        return "\n".join(product_infos)

    except Exception as e:
        print(f"[RDB 오류] 제품 조회 중 오류 발생: {e}")
        return "제품 정보 조회 중 오류가 발생했습니다."



# ===============================
# 7️⃣ 헬퍼 함수 - 성분 정보 조회  -체인2,체인4
# ===============================
def get_ingredient_info_from_rdb(ingredient_ids: List[str]) -> str:
    if not ingredient_ids:
        return "조회할 성분이 없습니다."

    query = text("SELECT korean_name, description, caution_grade FROM ingredients WHERE id IN :ids;")

    try:
        with db_engine.connect() as conn:
            result = conn.execute(query, {"ids": tuple(set(ingredient_ids))})
            rows = result.mappings().all()

        if not rows:
            return "관련 성분 정보를 찾지 못했습니다."

        ingredient_infos = [
            f"- {r['korean_name']}: {r['description']}" for r in rows
        ]
        return "\n".join(ingredient_infos)

    except Exception as e:
        print(f"[RDB 오류] 성분 정보 조회 중 오류 발생: {e}")
        return "성분 정보 조회 중 오류가 발생했습니다."
    


