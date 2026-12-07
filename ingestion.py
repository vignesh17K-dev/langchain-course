import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone


load_dotenv()

if __name__ == "__main__":
    print("loading")
    loader = UnstructuredLoader(
        file_path="mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1000000,
    )
    document = loader.load()

    print("splitting")
    text_splitting = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitting.split_documents(document)
    print(f"text - {len(texts)}")

    print("embedding")
    embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")

    print("ingestion")
    PineconeVectorStore.from_documents(
        texts, embedding=embeddings, index_name=os.environ["INDEX_NAME"]
    )

    print("finish")

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(name=os.environ["INDEX_NAME"])
    print(index.describe_index_stats())
