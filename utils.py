import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_pdfs(files):
    text = ""
    for file in files:
        pdf = fitz.open(stream=file.read(), filetype="pdf")
        for page in pdf:
            text += page.get_text()
    return text


def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_text(text)