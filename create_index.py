import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()


if __name__ == "__main__":
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = os.environ["INDEX_NAME"]

    if pc.has_index(index_name):
        pc.delete_index(index_name)
        print("index deleted")

    pc.create_index(
        name=index_name,
        metric="cosine",
        vector_type="dense",
        dimension=768,
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

    print("index created")

