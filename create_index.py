import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec


load_dotenv()


if __name__ == "__main__":
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = os.environ["INDEX_NAME"]

    if pc.has_index(index_name):
        pc.delete_index(index_name)
        print(f"delete index {index_name}")

    pc.create_index(
        name=index_name,
        vector_type="dense",
        dimension=768,  # nomic-embed-text; OpenAI ada-002/3-small is 1536
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

    print(f"creacted index {index_name}")
