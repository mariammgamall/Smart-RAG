# AI Knowledge & Reasoning Engine

A professional Retrieval-Augmented Generation (RAG) application built with Streamlit for querying PDF-based knowledge bases using semantic search and structured output.

## Overview

This project enables users to upload a PDF document, process it into searchable chunks, and ask questions about its contents. The app uses LangChain, FAISS, and Hugging Face embeddings to retrieve the most relevant context and present an answer in a structured JSON-style format.

## Internship Project Note

This project serves as the final project of my TIPS Hindawi Generative AI internship and highlights the practical application of the core concepts and techniques I developed throughout the program. It demonstrates my hands-on experience with retrieval-augmented generation, semantic search, embedding-based document processing, and the design of intelligent AI solutions for real-world use cases.

## Features

- Upload and ingest PDF documents
- Split documents into meaningful chunks for retrieval
- Build a vector database using FAISS
- Perform semantic similarity search over document content
- Display retrieved context and structured reasoning output
- Provide a simple, interactive Streamlit interface

## Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- Hugging Face Embeddings
- PyPDF

## Project Structure

- [app.py](app.py) - Main Streamlit application entry point

## Prerequisites

- Python 3.9+ recommended
- pip package manager
- A working internet connection for downloading embedding models

## Installation

1. Clone the repository or open the project folder.
2. Create and activate a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

3. Install the required dependencies:

```bash
pip install -U pip
pip install streamlit langchain langchain-community langchain-huggingface langchain-text-splitters faiss-cpu pypdf
```

## Running the App

Start the application with:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal in your browser.

## Usage

1. Upload a PDF file through the file uploader.
2. Wait for the document to be processed and indexed.
3. Enter a question related to the uploaded document.
4. Review the generated answer, retrieved context, and supporting chunks.

## Notes

- The app currently uses the lightweight Hugging Face embedding model `all-MiniLM-L6-v2`.
- Large PDFs may take longer to process depending on their size and content.
- For best performance, ensure you have sufficient memory and a stable Python environment.


