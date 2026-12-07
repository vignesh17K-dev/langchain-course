import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone 

load_dotenv()


if __name__ == "__main__":
    # 1. load the document
    print("loading")
    loader = UnstructuredLoader(
        file_path="doc.txt", max_character="1000000", chunking_strategy="basic"
    )
    document = loader.load()

    # 2. use text splitting to split the document
    print("text splitting")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    text = text_splitter.split_documents(document)

    # 3. create a emedding model
    print("embedding model")
    embedding_model = OllamaEmbeddings(model="nomic-embed-text:latest")

    # 4. vector database
    print("vector database")
    PineconeVectorStore.from_documents(
        text, embedding=embedding_model, index_name=os.environ["INDEX_NAME"]
    )

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(name=os.environ["INDEX_NAME"])
    print(index.describe_index_stats())
    
    