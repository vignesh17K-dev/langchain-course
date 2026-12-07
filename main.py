from operator import itemgetter
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser



load_dotenv()


print("initialization")

llm = ChatOllama(model="gemma3:1b", temperature=0)
embedding = OllamaEmbeddings(model="nomic-embed-text:latest")

vector_store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embedding
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

prompt = ChatPromptTemplate.from_template("""
         Answer the question based only on the following context:

{context}

Question: {question}
 
Provide a detailed answer:

""")


def format_doc(docs: list) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def main():

    chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_doc
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


if __name__ == "__main__":
    data = {"question": "How does the relationship system between Jason and Lucia work?"}
    chain = main()
    respones = chain.invoke(data)
    print(respones)
