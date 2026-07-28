from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

text = """
ABC Technologies provides 24 days of paid annual leave to all full-time employees.

Employees are allowed to work from home up to two days per week.

The company provides health insurance to employees and their immediate family members.

Employees receive an annual performance review at the end of each financial year.
"""

document = Document(page_content=text)

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks=text_splitter.split_documents([document])

embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector=embeddings.embed_query(
    chunks[0].page_content
)

vector_store=Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

retriever=vector_store.as_retriever(
    search_kwargs={'k':2}
)
