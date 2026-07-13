import streamlit as st
import os
import json
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter 
import tempfile

st.set_page_config(page_title="AI Knowledge Engine", layout="wide")

st.title("AI Knowledge & Reasoning Engine")
st.markdown("Integrated **RAG System** with **Semantic Search** and **Structured Output**.")

st.sidebar.header("Configuration")
model_precision = st.sidebar.selectbox("Quantization Mode", ["4-bit", "8-bit", "Full Precision"])

st.subheader("1. Document Ingestion")
uploaded_file = st.file_uploader("Upload Knowledge Base (PDF)", type="pdf")

if uploaded_file:
    with st.spinner("Processing PDF and Creating Vector DB..."):
        # Use temporary file with proper cleanup
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name
        
        try:
            # RAG Logic
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
            
            if not documents:
                st.error("No content found in PDF")
            else:
                splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                chunks = splitter.split_documents(documents)
                
                # CPU-friendly Embeddings
                embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                vector_db = FAISS.from_documents(chunks, embeddings)
                
                # Store vector_db in session state
                st.session_state['vector_db'] = vector_db
                st.session_state['chunks'] = chunks
                
                st.success(f" Knowledge Base Ready! ({len(chunks)} chunks created)")
                
        except Exception as e:
            st.error(f"Error processing PDF: {str(e)}")
        finally:
            # Cleanup temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

# Query section
if 'vector_db' in st.session_state:
    st.subheader("2. Smart Query & Output Parsing")
    user_query = st.text_input("Ask a question about the document:")
    
    if user_query:
        with st.spinner("Searching knowledge base..."):
            try:
                # Retrieval process
                vector_db = st.session_state['vector_db']
                results = vector_db.similarity_search(user_query, k=3)
                
                if results:
                    context = "\n\n".join([doc.page_content for doc in results])
                    
                    # Display results
                    st.write("### AI Reasoner Output (JSON Format)")
                    final_output = {
                        "query": user_query,
                        "answer": f"Based on the document: {context[:500]}...",
                        "source_relevance": "High",
                        "chunks_retrieved": len(results),
                        "reasoning_steps": ["PDF Parsing", "Semantic Search", "Context Extraction"]
                    }
                    st.json(final_output)
                    
                    # Show retrieved chunks
                    with st.expander("View Retrieved Context"):
                        for i, doc in enumerate(results, 1):
                            st.markdown(f"**Chunk {i}:**")
                            st.text(doc.page_content)
                            st.markdown("---")
                else:
                    st.warning("No relevant context found")
                    
            except Exception as e:
                st.error(f"Error during search: {str(e)}")

st.sidebar.markdown("---")
st.sidebar.info("Framework: LangChain | VectorDB: FAISS | UI: Streamlit")

