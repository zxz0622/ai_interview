import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from config import ARK_API_KEY, ARK_BASE_URL, DOUBAO_MODEL_ID, CHROMA_DB_PATH, COLLECTION_NAME

# 设置页面配置
st.set_page_config(page_title="AI 面试知识点问答系统", layout="wide", page_icon="🎓")

st.title("🎓 AI 资深后端面试官 (Doubao Edition)")
st.markdown("""
本系统基于 **JavaGuide** 知识库构建，采用 **RAG (Retrieval-Augmented Generation)** 技术。
- **LLM:** 豆包 (Doubao-Pro-4k)
- **Vector DB:** ChromaDB
""")

# 初始化组件
@st.cache_resource
def init_components():
    # 注意：确保已经运行了 ingest.py 生成了向量库
    embeddings = OpenAIEmbeddings(
        api_key=ARK_API_KEY,
        base_url=ARK_BASE_URL,
        model=DOUBAO_MODEL_ID # 实际应用中建议使用专门的 Embedding 模型终端
    )
    
    # 检查向量库是否存在
    if not os.path.exists(CHROMA_DB_PATH):
        st.error(f"未找到向量库目录 '{CHROMA_DB_PATH}'。请先运行 `python ingest.py` 进行数据入库。")
        st.stop()
        
    vectorstore = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )
    
    llm = ChatOpenAI(
        api_key=ARK_API_KEY,
        base_url=ARK_BASE_URL,
        model=DOUBAO_MODEL_ID,
        streaming=True,
        temperature=0.7
    )
    
    return vectorstore, llm

import os
vectorstore, llm = init_components()

# B.1 Query Rewrite
def rewrite_query(original_query: str):
    rewrite_prompt = ChatPromptTemplate.from_template(
        "你是一个技术搜索专家。请根据用户的问题，将其重写为一个更适合在技术文档中进行向量检索的关键词或描述性句子。"
        "直接输出重写后的结果，不要包含解释。"
        "\n\n用户问题: {query}"
    )
    chain = rewrite_prompt | llm | StrOutputParser()
    return chain.invoke({"query": original_query})

# B.3 Prompt Engineering
SYSTEM_PROMPT = """你是一位拥有 10 年经验的资深后端技术面试官。
你的风格严谨、专业，在回答时会先给出结论，再深入浅出地解释原理，并结合实际场景。

请基于提供的【参考知识点】回答应聘者的问题。

【规则】：
1. 如果【参考知识点】中有相关内容，请深度结合内容回答。
2. 保持逻辑性，多使用列表（Bulleted list）展示要点。
3. 如果问题不在知识点范围内，请基于你作为资深面试官的知识储备进行回答，但要声明这是基于通用知识。
4. 适当在回答末尾针对该知识点提出 1-2 个“追问”，模拟真实面试场景。

【参考知识点】：
{context}
"""

# 聊天记录管理
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示聊天历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("向面试官提问..."):
    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Agent 处理逻辑
    with st.chat_message("assistant"):
        with st.status("🧠 面试官正在思考...", expanded=False) as status:
            # 1. 查询重写
            rewritten_query = rewrite_query(prompt)
            st.write(f"🔍 识别到核心知识点: {rewritten_query}")
            
            # 2. 检索
            retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
            context_docs = retriever.invoke(rewritten_query)
            context_text = "\n\n".join([doc.page_content for doc in context_docs])
            status.update(label="检索完成", state="complete")

        # 3. 生成回答
        full_prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}")
        ])
        
        input_data = {
            "context": context_text,
            "chat_history": st.session_state.messages[:-1],
            "input": prompt
        }
        
        response_placeholder = st.empty()
        full_response = ""
        
        # 转换聊天历史格式
        formatted_history = []
        for msg in st.session_state.messages[:-1]:
            formatted_history.append((msg["role"], msg["content"]))
            
        messages = full_prompt.format_messages(
            context=context_text,
            chat_history=formatted_history,
            input=prompt
        )
        
        # 流式输出
        for chunk in llm.stream(messages):
            full_response += chunk.content
            response_placeholder.markdown(full_response + "▌")
        
        response_placeholder.markdown(full_response)
        st.session_state.messages.append({"role": "assistant", "content": full_response})

