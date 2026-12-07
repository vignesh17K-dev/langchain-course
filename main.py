from operator import itemgetter
import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


print("initializing")
# 1. initailise llm model
llm = ChatOllama(model="gemma3:1b", temperature=0)

# 2. initailise emdding model
embedding = OllamaEmbeddings(model="nomic-embed-text:latest")

# 3. get vector database
vector_store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embedding
)

# 4. To search the vector store and provide top 5 results
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# 5. Create a prompt template
prompt_template = ChatPromptTemplate.from_template("""
         Answer the question based only on the following context:

{context}

Question: {question}
 
Provide a detailed answer:

""")


def format_doc(docs: list) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


# Implement 1 without LCEL
def retrieval_without_langchain(question):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """

    # 1. get relevant documents based on query
    document = retriever.invoke(question)

    # 2. format that documents
    formated_doc = format_doc(document)

    # 3. format the prompt with context and query
    messages = prompt_template.format_messages(question=question, context=formated_doc)

    # 4. invoke llm call
    response = llm.invoke(messages)

    # 5. Return the response
    return response.content


# Implement 2 with LCEL
def create_retrieval_with_langchain():
        # LCEL doesn't execute string only executable function as allowed in LCEL
        # RunnablePassthrough execute and keeps the input unchanged example -> question here 
        # RunnablePassthrough.assign Add or update dictionary fields example here , context is assigned to the dic field 

        # itemgetter is used to get the item in data based on key example 

        # data = {
        #      "question":"hello world"
        # }
        # get_question = itemgetter("question") 
        # get_question(data)

    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_doc
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return retrieval_chain


if __name__ == "__main__":
    query = "what is Pinecone in machine learning?"
    # print(retrieval_without_langchain(query))
    retrieval_function = create_retrieval_with_langchain()
    result = retrieval_function.invoke({"question": query})
    print(result)
