# RAG_LaborLaw
好的，我已將您提供的所有程式碼和流程，以及前面為您撰寫的 README 內容，整理成一個完整的 Markdown (`.md`) 檔案格式。

這個 Markdown 文件包含了從環境設定、程式碼片段到執行步驟的完整說明，非常適合直接用作專案文件或筆記。

-----

# 📖 勞動基準法 RAG 實戰筆記 (LangChain + Ollama + Pinecone)

## 🎯 專案目標

本專案旨在建立一個基於檢索增強生成 (RAG) 架構的法律問答系統。系統使用《勞動基準法》PDF 文件作為知識庫，並透過 Ollama 部署的 Llama3 模型提供精確的法律諮詢回答。

## 🛠️ 技術棧

| 類別 | 組件 | 詳細說明 |
| :--- | :--- | :--- |
| **LLM** | Ollama (Llama3) | 運行 Llama3 進行問答生成。 |
| **嵌入** | Ollama (`bge-large-zh-v1.5`) | 專為中文設計的向量嵌入模型。 |
| **框架** | LangChain | 串聯 RAG 組件。 |
| **向量庫** | Pinecone | 儲存並檢索法條向量。 |
| **文件** | PyMuPDFLoader | 載入 PDF 文件。 |
| **環境** | Google Colab | 雲端執行環境。 |

## ⚙️ 環境設置與啟動

### 1\. Ollama 服務啟動

在您的本機或伺服器上安裝並啟動 Ollama 服務。

```bash
# 1. 下載並安裝 Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. 下載所需的模型
ollama pull llama3
ollama pull quentinz/bge-large-zh-v1.5
```

### 2\. 解決網路連線問題 (Colab/外部連線)

為了讓 Colab 或其他外部環境能夠連線到 Ollama，需要將其監聽位址從預設的 `127.0.0.1` 修改為 `0.0.0.0`。

```bash
# 使用 ngrok 或其他穿透工具公開服務後，啟動 Ollama
OLLAMA_HOST=0.0.0.0 ollama serve
```

> ⚠️ **注意:** 請將程式碼中的 `ollama_url` 替換為您的 ngrok 或公開網址。
>
> ```python
> ollama_url = "https://hypochromic-margret-noncorruptibly.ngrok-free.dev" # <-- 請替換為您的實際網址
> ```

### 3\. Python 套件安裝

在 Google Colab 或您的 Python 環境中安裝所需的函式庫。

```bash
!pip install langchain-community langchain-openai langchain-pinecone pymupdf pinecone-client
```

## 💻 程式碼實作

### 核心設定與文件載入

```python
from google.colab import drive
from pprint import pprint
from langchain_community.document_loaders import PyMuPDFLoader
import os
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.documents import Document 
import re 

# 設置您的 Pinecone API Key
# 必須在程式碼一開始就設定好
os.environ["PINECONE_API_KEY"] = "YOUR_PINECONE_API_KEY" # <--- 請替換！

# Mount Google Drive
drive.mount('/content/drive')

# 檔案路徑
pdf_path = '/content/drive/My Drive/勞動基準法.pdf'

# 初始化 Ollama 服務網址
ollama_url = "https://hypochromic-margret-noncorruptibly.ngrok-free.dev" # <--- 請替換！

# 載入 PDF
if os.path.exists(pdf_path):
    loader = PyMuPDFLoader(file_path=pdf_path)
    documents = loader.load()
    print("文件載入成功。")
    # pprint(documents[:2]) 
else:
    print(f"錯誤：找不到檔案 {pdf_path}，請檢查路徑是否正確。")
```

### 1\. 客製化文件切割策略

採用自定義函式 `custom_text_splitter_with_metadata`，以確保文件是按「條文」進行分割，而不是簡單的字元數分割，這對於法律文件非常重要。

```python
def custom_text_splitter_with_metadata(documents):
    chunks = []
    current_chunk = ""
    current_page = 0
    current_article = ""
    # 假設你的文件在每個條文開頭都有「第 X 條」這樣的標記
    article_pattern = r'第\s*\d+\s*條' 

    for doc in documents:
        page_number = doc.metadata.get('page', 0)
        text = doc.page_content

        lines = text.split('\n')
        for line in lines:
            match = re.search(article_pattern, line)
            if match:
                # 發現新條文，將舊的區塊保存起來
                if current_chunk.strip():
                    new_doc = Document(
                        page_content=current_chunk,
                        metadata={
                            "source": pdf_path,
                            "page": current_page,
                            "article": current_article
                        }
                    )
                    chunks.append(new_doc)

                # 重設新的區塊
                current_article = match.group(0).strip()
                current_chunk = line + "\n"
                current_page = page_number
            else:
                # 屬於當前條文的內容，繼續累積
                current_chunk += line + "\n"

    # 處理最後一個區塊
    if current_chunk.strip():
        new_doc = Document(
            page_content=current_chunk,
            metadata={
                "source": pdf_path,
                "page": current_page,
                "article": current_article
            }
        )
        chunks.append(new_doc)

    return chunks

# 呼叫客製化切割函式
chunks = custom_text_splitter_with_metadata(documents)
# pprint(chunks[:3]) # 這裡只印出前三個條文區塊作為確認
```

### 2\. 初始化模型與向量資料庫

初始化 LLM 和嵌入模型，並設定 Pinecone 索引。

```python
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 初始化 Ollama 模型
llm = Ollama(model="llama3", base_url=ollama_url)
embeddings = OllamaEmbeddings(model="quentinz/bge-large-zh-v1.5", base_url=ollama_url)

# Pinecone 初始化
api_key = os.environ["PINECONE_API_KEY"]
pc = Pinecone(api_key=api_key)
index_name = "labour-standards-act4"

# 檢查與建立索引 (如果不存在)
existing_indexes = [index['name'] for index in pc.list_indexes()]

if index_name not in existing_indexes:
    print(f"索引 '{index_name}' 不存在。現在建立中...")
    pc.create_index(
        name=index_name,
        dimension=1024, # bge-large-zh-v1.5 的維度
        metric='cosine',
        spec=ServerlessSpec(cloud='aws', region='us-east-1')
    )
    print(f"索引 '{index_name}' 建立成功。")
else:
    print(f"索引 '{index_name}' 已經存在。跳過建立步驟。")

# 將文件轉為向量並上傳到 Pinecone
vectorstore = PineconeVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name=index_name,
)
```

### 3\. 建立 RAG 鏈結

建立檢索器和 RAG 提示模板，以確保回答基於檢索到的法條內容。

```python
# 建立檢索器，檢索 top 10 的相關區塊
retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

# RAG 提示模板：強調「嚴格根據文件」、「條列式」、「提供條文號碼」
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "你是一位精通勞動基準法的法律顧問，請**嚴格根據**提供的文件內容來回答問題。如果文件沒有任何相關資訊，請誠實地說你無法回答。不要提供任何個人見解或額外資訊。\n文件內容: {context} ，- `請以條列式方式回答。``請提供相關的條文號碼。``若有多個相關條文，請將它們都列出。`"
    ),
    ("user", "{input}")
])

# 建立 RAG 鏈
rag_chain = (
    {"context": retriever, "input": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)
```

### 4\. 運行測試

測試 RAG 系統的問答效果。

```python
# --- 測試你的 RAG 系統 ---
question = "請問勞動契約分為哪幾種？"
print(f"問題: {question}")
response = rag_chain.invoke(question)
print("\n--- RAG 回覆 ---")
print(response)

# question_2 = "勞工名卡要保存多久？"
# response_2 = rag_chain.invoke(question_2)
# print(response_2)
```

-----

