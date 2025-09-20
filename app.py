import boto3
import streamlit as st
from langchain_aws.embeddings.bedrock import BedrockEmbeddings
from langchain_aws import ChatBedrock
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

## Bedrock client
client = boto3.client("bedrock-runtime", region_name="us-east-1")
bedrock_embeddings = BedrockEmbeddings(model_id="amazon.titan-embed-text-v1", client=client)

## Data ingestion
def data_ingestion():
    '''ingest the PDF files and split into chunks'''
    loader = PyPDFDirectoryLoader("data")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    docs = text_splitter.split_documents(documents)
    return docs

## Vector Embedding and vector store
def vector_store_from_docs(docs):
    '''create the vector store from the documents'''
    vectorstore = FAISS.from_documents(docs, bedrock_embeddings)
    vectorstore.save_local("faiss_index")

def get_claude_llm():
    '''create the Anthropic Model'''
    llm = ChatBedrock(model_id="anthropic.claude-3-haiku-20240307-v1:0",
                    client=client,
                    temperature=0.5,
                     )
    return llm

def get_llama2_llm():
    '''create the Llama2 Model'''
    llm = ChatBedrock(model_id = "meta.llama3-8b-instruct-v1:0",
                    client = client,
                    temperature=0.5,
                     )
    return llm

prompt_template = """

Human: Use the following pieces of context to provide a concise answer 
to the question at the end. Summarize your answer with no less than
250 words with detailed explantions. If you don't know the answer, 
just say that you don't know, don't try to make up an answer.
<context>
{context}
</context

Question: {question}

Assistant:"""

prompt = PromptTemplate(
    template = prompt_template, 
    input_variables = ["context", "question"]
)

def get_llm_response(llm, vectorstore, query):
    '''get the response from the LLM'''
    qa = RetrievalQA.from_chain_type(
        llm = llm,
        chain_type = "stuff",
        retriever = vectorstore.as_retriever(
            search_type = "similarity", 
            search_kwargs = {"k": 3}
            ),
        return_source_documents = True,
        chain_type_kwargs = {"prompt": prompt}
        )
    answer = qa.invoke ({"query":query})
    return answer['result']


def main():
    '''Streamlit app to chat with PDF files'''
    st.set_page_config("Chat PDF")
    st.header("Chat with PDF files on AWS Bedrock")
    user_question = st.text_input("Ask a Question from the PDF Files")

    with st.sidebar:
        st.title("Update or Create Vector Store:")
        
        if st.button("Vectors Update"):
            with st.spinner("Processing..."):
                docs = data_ingestion()
                vector_store_from_docs(docs)
                st.success("Done")

    if st.button("Claude Output"):
        with st.spinner("Processing..."):
            faiss_index = FAISS.load_local("faiss_index", bedrock_embeddings, allow_dangerous_deserialization=True)
            llm = get_claude_llm()
            st.write(get_llm_response(llm, faiss_index, user_question))
            st.success("Done")

    if st.button("Llama2 Output"):
        with st.spinner("Processing..."):
            faiss_index = FAISS.load_local("faiss_index", bedrock_embeddings, allow_dangerous_deserialization=True)
            llm = get_llama2_llm()
            st.write(get_llm_response(llm, faiss_index, user_question))
            st.success("Done")

if __name__ == "__main__":
    main()














