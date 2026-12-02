import os
import re
import fitz  # PyMuPDF
from docx import Document


def clean_text(text: str) -> str:
    """
    Generic text cleaning.
    Does NOT hardcode any document-specific rules.
    """

    if not text:
        return ""

    # normalize line endings
    text = text.replace("\r", "\n")

    # remove trailing spaces
    text = re.sub(r"[ \t]+", " ", text)

    # remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_pdf(pdf_path):
    """
    Extract text from every page using PyMuPDF.
    """

    doc = fitz.open(pdf_path)

    pages = []

    for page_num, page in enumerate(doc, start=1):

        text = page.get_text("text")

        text = clean_text(text)

        if not text:
            continue

        pages.append(
            f"===== PAGE {page_num} =====\n{text}"
        )

    doc.close()

    return "\n\n".join(pages)


def extract_docx(docx_path):

    doc = Document(docx_path)

    paragraphs = []

    for para in doc.paragraphs:

        txt = clean_text(para.text)

        if txt:
            paragraphs.append(txt)

    return "\n\n".join(paragraphs)


def extract_text_file(path):

    with open(path, "r", encoding="utf-8") as f:

        return clean_text(f.read())


def standardize_document(
    input_path,
    output_path="documents/cleaned_input.txt"
):

    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)

    ext = os.path.splitext(input_path)[1].lower()

    print(f"Reading {input_path}")

    if ext == ".pdf":

        text = extract_pdf(input_path)

    elif ext in [".docx", ".doc"]:

        text = extract_docx(input_path)

    elif ext in [".txt", ".md"]:

        text = extract_text_file(input_path)

    else:
        raise ValueError(f"Unsupported file type: {ext}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"\nSaved cleaned text to:\n{output_path}")

    return output_path


if __name__ == "__main__":

    INPUT_FILE = "/content/documents/MAVR_Company_Knowledge_Base_Handbook_APPROVED_14_Nov_2026.pdf"
    standardize_document(INPUT_FILE)