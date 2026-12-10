
import os

from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_core.embeddings import Embeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5

class LocalTfidfEmbeddings(Embeddings):
    def __init__(self, max_features: int = 1000):
        self.vectorizer = TfidfVectorizer(max_features=max_features)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.vectorizer.fit_transform(texts).toarray().tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.vectorizer.transform([text]).toarray()[0].tolist()

print("Chargement des documents PDF...")
loader = PyPDFDirectoryLoader("data/")
docs = loader.load()
print(f"{len(docs)} pages chargées.")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)
chunks = splitter.split_documents(docs)
print(f"{len(chunks)} chunks générés.")

print("Création des embeddings et de l'index FAISS...")
embeddings = LocalTfidfEmbeddings(max_features=1000)
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

template = """tu es un assistant pédagogique. Réponds à la question uniquement en te basant sur le contexte fourni ci-dessous, dans la même langue que la question posée.
Si la réponse ne se trouve pas dans le contexte, dis exactement : "Je ne trouve pas cette information dans les documents fournis."

Contexte :
{context}

Question : {question}

Réponse :"""

prompt = PromptTemplate.from_template(template)

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\n=== Mini RAG prêt ! (tape 'quit' pour quitter) ===")
while True:
    question = input("\nTa question : ")
    if question.lower() in ["quit", "exit", "q"]:
        break

    reponse = rag_chain.invoke(question)
    print(f"\nRéponse :\n{reponse}")
