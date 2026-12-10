# T5 Text Summarizer - Streamlit Deployment

A Streamlit web application for text summarization using a fine-tuned T5-small model.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the App
```bash
streamlit run streamlit_app.py
```

The app will open at **http://localhost:8501**

## Project Structure

```
text-summary-web/
├── streamlit_app.py          # Main Streamlit application
├── requirements.txt          # Python dependencies
├── .streamlit/
│   └── config.toml          # Streamlit configuration
├── checkpoint-176784/       # Fine-tuned T5 model checkpoint
│   ├── config.json
│   ├── model.safetensors
│   └── ... (other model files)
└── README.md                # This file
```

## Model Details

- **Architecture:** T5ForConditionalGeneration (T5-small)
- **Parameters:** ~60M (6 layers, 512 d_model, 8 heads)
- **Fine-tuned for:** Dialogue summarization
- **Max input length:** 512 tokens
- **Max output length:** 60 tokens
- **Generation:** Beam search (num_beams=4), no_repeat_ngram_size=2

## Deployment Options

### Local Development
```bash
streamlit run streamlit_app.py --server.port 8501
```

### Streamlit Community Cloud
1. Push this repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Set main file: `text-summary-web/streamlit_app.py`
5. Deploy!

### Docker Deployment
```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY text-summary-web/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY text-summary-web/ .

EXPOSE 8501

CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t t5-summarizer .
docker run -p 8501:8501 t5-summarizer
```

### Hugging Face Spaces
1. Create a new Space on Hugging Face (select Streamlit SDK)
2. Upload all files from `text-summary-web/`
3. The Space will auto-detect `streamlit_app.py` and deploy

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Transformers 4.30+
- Streamlit 1.65+

## GPU Support

The app automatically detects CUDA and uses GPU if available. For CPU-only environments, it falls back to CPU inference.

## License

This project uses a fine-tuned T5-small model. Please check the original T5 model license (Apache 2.0) and your fine-tuning data license.