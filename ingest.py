import os
import glob
from typing import List
from git import Repo
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from config import ARK_API_KEY, ARK_BASE_URL, DOUBAO_MODEL_ID, CHROMA_DB_PATH, COLLECTION_NAME, JAVAGUIDE_REPO_URL, DATA_PATH

def clone_repo():
    if not os.path.exists(DATA_PATH):
        print(f"正在克隆仓库 {JAVAGUIDE_REPO_URL}...")
        Repo.clone_from(JAVAGUIDE_REPO_URL, DATA_PATH)
    else:
        print("仓库已存在，跳过克隆。")

def load_md_files() -> List[Document]:
    documents = []
    # 递归查找所有 md 文件，排除一些不必要的目录
    md_files = glob.glob(f"{DATA_PATH}/**/*.md", recursive=True)
    for file_path in md_files:
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            documents.extend(loader.load())
        except Exception as e:
            print(f"加载文件 {file_path} 失败: {e}")
    return documents

def extract_qa_pairs(documents: List[Document]):
    """
    使用 LLM 提取 QA 对 (示例实现)
    注意：在实际大规模处理时，这可能非常耗时且产生大量 Token 消耗
    """
    llm = ChatOpenAI(
        api_key=ARK_API_KEY,
        base_url=ARK_BASE_URL,
        model=DOUBAO_MODEL_ID,
        streaming=False
    )
    
    # 简化版：这里只是演示逻辑，实际可以使用更复杂的 Prompt
    # 为了演示，我们只对前几个文档进行处理，或者直接跳过进入标准 RAG
    print("正在进行 QA 提取 (此处为示例逻辑)...")
    return documents

def split_documents(documents: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)

def run_ingestion():
    clone_repo()
    docs = load_md_files()
    print(f"共加载 {len(docs)} 个文档")
    
    # 根据需求 A.2 提取 QA (在大规模数据下建议分批或离线处理)
    # docs = extract_qa_pairs(docs) 
    
    split_docs = split_documents(docs)
    print(f"切分为 {len(split_docs)} 个片段")
    
    embeddings = OpenAIEmbeddings(
        api_key=ARK_API_KEY,
        base_url=ARK_BASE_URL,
        model=DOUBAO_MODEL_ID # 假设使用相同的终端或者专门的 Embedding ID
    )
    
    print("正在存入向量数据库...")
    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH,
        collection_name=COLLECTION_NAME
    )
    print("入库完成！")

if __name__ == "__main__":
    run_ingestion()

