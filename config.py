import os
from dotenv import load_dotenv

load_dotenv()

# 火山引擎相关配置
ARK_API_KEY = os.getenv("ARK_API_KEY", "")
ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DOUBAO_MODEL_ID = os.getenv("DOUBAO_MODEL_ID", "ep-xxxxxxxx-xxxx")  # 替换为你的推理终端 ID
EMBEDDING_MODEL_ID = os.getenv("EMBEDDING_MODEL_ID", "ep-xxxxxxxx-xxxx") # 如果使用火山 Embedding

# 向量数据库配置
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "java_guide_interview"

# 数据源
JAVAGUIDE_REPO_URL = "https://github.com/Snailclimb/JavaGuide.git"
DATA_PATH = "./data/JavaGuide"

