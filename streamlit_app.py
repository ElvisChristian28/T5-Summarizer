"""
T5 Text Summarizer - Streamlit App
A single-file Streamlit application for text summarization using a fine-tuned T5 model.
"""

import re
import streamlit as st
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="T5 Text Summarizer",
    page_icon=":material/summarize:",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Custom CSS for better styling
st.markdown("""
<style>
    .stTextArea textarea {
        font-family: 'Segoe UI', system-ui, sans-serif;
        font-size: 16px;
        line-height: 1.5;
    }
    .summary-output {
        background-color: var(--secondary-background-color);
        border-radius: 8px;
        padding: 1.5rem;
        margin-top: 1rem;
        border: 1px solid var(--border-color);
    }
    .summary-label {
        font-weight: 600;
        color: var(--text-color);
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading T5 model...")
def load_model_and_tokenizer():
    """Load the fine-tuned T5 model and tokenizer. Cached across reruns."""
    BASE_DIR = Path(__file__).resolve().parent
    checkpoint_dir = BASE_DIR / "checkpoint-176784"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    model = T5ForConditionalGeneration.from_pretrained(
        checkpoint_dir,
        local_files_only=True
    ).to(device)
    model.eval()

    return model, tokenizer, device


def clean_text(text: str) -> str:
    """Clean input text for summarization."""
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", "", text)
    return text.strip().lower()


def summarize_dialogue(dialogue: str, model, tokenizer, device) -> str:
    """Generate summary from dialogue text."""
    cleaned_text = clean_text(dialogue)

    inputs = tokenizer(
        cleaned_text,
        return_tensors="pt",
        max_length=512,
        truncation=True,
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=60,
            num_beams=4,
            no_repeat_ngram_size=2,
        )

    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return summary


def capitalize_first_letter(text: str) -> str:
    """Capitalize the first letter of a string."""
    if not text:
        return ""
    return text[0].upper() + text[1:]


# Load model and tokenizer (cached)
model, tokenizer, device = load_model_and_tokenizer()

# App Header
st.title(":material/summarize: T5 Text Summarizer")
st.caption("Fine-tuned T5-small model for dialogue summarization")

# # Description
# with st.expander(":material/info: How to use", expanded=False):
#     st.markdown("""
#     1. **Enter or paste** your dialogue/text in the text area below
#     2. Click **Summarize** to generate a summary
#     3. The model will process your text and return a concise summary
    
#     **Model details:** Fine-tuned T5-small (6 layers, 512 d_model) on dialogue summarization task.
#     """)

# Input section
st.subheader("Input Text")
dialogue = st.text_area(
    label="Enter your dialogue or text to summarize",
    placeholder="Paste your dialogue here...",
    height=250,
    help="Maximum 512 tokens will be processed. Longer texts will be truncated.",
    label_visibility="collapsed",
)

# Summarize button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    summarize_clicked = st.button(
        ":material/auto_awesome: Summarize",
        type="primary",
        use_container_width=True,
        disabled=not dialogue.strip(),
    )

# Output section
if summarize_clicked and dialogue.strip():
    with st.spinner("Generating summary..."):
        try:
            summary = summarize_dialogue(dialogue, model, tokenizer, device)
            summary = capitalize_first_letter(summary)
            
            st.markdown("---")
            st.subheader(":material/description: Summary")
            
            st.markdown(
                f'<div class="summary-output">'
                f'<span class="summary-label">Generated Summary</span>'
                f'<p style="margin: 0; white-space: pre-wrap;">{summary}</p>'
                f'</div>',
                unsafe_allow_html=True
            )
            
            # Copy button
            # st.code(summary, language=None, line_numbers=False)
            
        except Exception as e:
            st.error(f"Error generating summary: {str(e)}")