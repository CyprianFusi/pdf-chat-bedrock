<div align="center">
  <img src="https://raw.githubusercontent.com/CyprianFusi/pdf-chat-bedrock/main/assets/binati_logo.png" alt="BINATI AI Logo" width="75"/><strong></strong>

  # Chat with PDF Files using AWS Bedrock

  _By **BINATI AInalytics**_
</div>


A Streamlit application that enables you to chat with your PDF documents using AWS Bedrock's powerful AI models. This application implements a Retrieval Augmented Generation (RAG) system that processes PDF files, creates vector embeddings, and allows you to ask questions about the content.

# Demo
![AWS Demo](assets/ui_1.png)
![AWS Demo](assets/ui_2.png)
![AWS Demo](assets/ui_3.png)
![AWS Demo](assets/ui_4.png)
![AWS Demo](assets/ui_5.png)
![AWS Demo](assets/ui_6.png)


## Features

- **PDF Document Processing**: Automatically loads and processes PDF files from a local directory
- **Vector Search**: Uses FAISS vector store with Amazon Titan embeddings for efficient document retrieval
- **Multiple AI Models**: Choose between Claude 3 Haiku and Llama 3 models for generating responses
- **Interactive Web Interface**: Clean Streamlit interface for easy interaction
- **Persistent Vector Storage**: Save and load vector embeddings for faster subsequent queries

## Architecture

The application follows a standard RAG pipeline:

1. **Document Ingestion**: PDFs are loaded and split into manageable chunks
2. **Embedding Generation**: Text chunks are converted to vector embeddings using Amazon Titan
3. **Vector Storage**: Embeddings are stored in a FAISS index for fast retrieval
4. **Query Processing**: User questions are embedded and matched against stored documents
5. **Response Generation**: Relevant context is sent to AI models (Claude or Llama) for answer generation

## Prerequisites

- AWS Account with Bedrock access
- AWS credentials configured (via AWS CLI, environment variables, or IAM roles)
- Python 3.8+
- Access to the following Bedrock models:
  - `amazon.titan-embed-text-v1` (for embeddings)
  - `anthropic.claude-3-haiku-20240307-v1:0`
  - `meta.llama3-8b-instruct-v1:0`

## Installation

1. Clone the repository:
```bash
git clone https://github.com/CyprianFusi/pdf-chat-bedrock.git
cd pdf-chat-bedrock
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `data` directory and place your PDF files:
```bash
mkdir data
# Copy your PDF files to the data directory
```

4. Configure AWS credentials (if not already done):
```bash
aws configure
```

## Usage

1. **Start the application**:
```bash
streamlit run app.py
```

2. **Process your PDFs**:
   - Click "Vectors Update" in the sidebar to process PDF files and create vector embeddings
   - This step needs to be done once or whenever you add new PDF files

3. **Ask questions**:
   - Enter your question in the text input field
   - Choose your preferred AI model by clicking either "Claude Output" or "Llama2 Output"
   - Wait for the model to process and return a detailed response

## Configuration

### Model Settings

The application uses the following default configurations:

- **Embedding Model**: `amazon.titan-embed-text-v1`
- **Claude Model**: `anthropic.claude-3-haiku-20240307-v1:0`
- **Llama Model**: `meta.llama3-8b-instruct-v1:0`
- **Temperature**: 0.5 (for balanced creativity and accuracy)
- **Chunk Size**: 10,000 characters with 1,000 character overlap
- **Retrieval**: Top 3 most similar documents

### Customization

You can modify the following parameters in `app.py`:

```python
# Text splitting parameters
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=10000,    # Adjust chunk size
    chunk_overlap=1000   # Adjust overlap
)

# Model temperature
temperature=0.5  # Range: 0.0 (deterministic) to 1.0 (creative)

# Number of retrieved documents
search_kwargs={"k": 3}  # Retrieve top K similar chunks
```

## Project Structure

```
pdf-chat-bedrock/
├── app.py              # Main application file
├── data/               # Directory for PDF files
├── faiss_index/        # Generated vector store (created after first run)
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## AWS Bedrock Models

### Claude 3 Haiku
- Fast, cost-effective model good for simple tasks
- Excellent for summarization and Q&A
- Lower latency compared to larger models

### Llama 3 8B
- Open-source model with strong performance
- Good balance of capability and speed
- Competitive alternative to proprietary models

## Troubleshooting

### Common Issues

1. **AWS Credentials Error**:
   - Ensure AWS credentials are properly configured
   - Check if your AWS account has Bedrock access in the us-east-1 region

2. **Model Access Denied**:
   - Request access to Bedrock models in the AWS Console
   - Some models require approval before use

3. **Memory Issues with Large PDFs**:
   - Reduce chunk_size parameter
   - Process fewer documents at once
   - Consider using a more powerful machine

4. **FAISS Index Not Found**:
   - Click "Vectors Update" to create the vector store first
   - Ensure the faiss_index directory exists

### Performance Tips

- **Optimize chunk size**: Smaller chunks (5000-8000) for precise answers, larger chunks (10000+) for broader context
- **Adjust retrieval count**: Increase `k` value for more comprehensive context
- **Use appropriate temperature**: Lower values (0.1-0.3) for factual queries, higher values (0.7-0.9) for creative tasks

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## License

This project is open source and available under the [MIT License](https://raw.githubusercontent.com/Dogfalo/materialize/master/LICENSE).

## Acknowledgments

- Built with [LangChain](https://langchain.com/) framework
- Powered by [AWS Bedrock](https://aws.amazon.com/bedrock/) AI models
- Vector search provided by [FAISS](https://faiss.ai/)
- Web interface created with [Streamlit](https://streamlit.io/)