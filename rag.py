from dotenv import load_dotenv
from uuid import uuid4
from pathlib import Path
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

os.environ["ANONYMIZED_TELEMETRY"] = "False"

import logging
logging.getLogger("chromadb").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


CHUNK_SIZE=1000
load_dotenv()
dir_path = Path(__file__).parent/"resources/vector_store"

llm = None
vector_store = None

def initialise_components():
    global llm, vector_store
    if llm is None:
        print( "Initialising LLM")
        llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3, max_tokens=500)
    if vector_store is None:
        print( "Initialising vector store")
        ef = HuggingFaceEmbeddings(model_name="Alibaba-NLP/gte-base-en-v1.5", model_kwargs = {"trust_remote_code":True})
        vector_store = Chroma(
            collection_name="real_estate",
            persist_directory=str(dir_path),
            embedding_function = ef
        )

def process_urls(urls):
    yield "Initialising components..✅"
    initialise_components()
    yield "Resetting vector db..✅"
    vector_store.reset_collection()
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()
    splitter = RecursiveCharacterTextSplitter(separators=["\n\n","\n","."," ",""], chunk_size=CHUNK_SIZE, chunk_overlap=150)
    yield "Splitting text into chunks..✅"
    docs = splitter.split_documents(data)
    uuids = [str(uuid4()) for _ in range(len(docs))]
    yield "Adding documents to vector store..✅"
    vector_store.add_documents(docs, ids=uuids)
    yield "Done adding documents to vector store..✅"

def generate_answer(query):

    if vector_store is None:
        raise RuntimeError(
            "Vector store initialization failed"
        )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 5}
    )
    docs = retriever.invoke(query)

    for i, doc in enumerate(docs):
        print(f"\nDocument {i + 1}")
        print("Content:", doc.page_content)
        print("Source:", doc.metadata.get("source"))

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
        You are a helpful question-answering assistant.

        Answer using only the provided context.
        Carefully read all the context before answering.

        If the answer is present in the context,
        provide it accurately.

        If the answer is genuinely unavailable,
        say "I don't know".

        Context:
        {context}
        """),
        ("human", "{input}")
    ])
    document_chain = create_stuff_documents_chain(
        llm, prompt
    )

    chain = create_retrieval_chain(
        retriever, document_chain
    )

    result = chain.invoke({"input": query})

    print("Answer:", result["answer"])
    sources = list(dict.fromkeys(
        doc.metadata.get("source")
        for doc in result["context"]
        if doc.metadata.get("source")
    ))

    print("Sources: ", sources)

    return result["answer"],sources



if __name__=='__main__':
    urls = ["https://www.consumerfinance.gov/data-research/research-reports/data-spotlight-the-impact-of-changing-mortgage-interest-rates/",
        "https://www.kotak.bank.in/en/stories-in-focus/loans/home-loan/home-loan-interest-rate-history-india.html",
            "https://www.paisabazaar.com/home-loan/interest-rates/"]

    process_urls(urls)
    generate_answer("What are home loan interest rates today?")