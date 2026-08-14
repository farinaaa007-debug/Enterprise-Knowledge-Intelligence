from pathlib import Path
from pypdf import PdfReader
from docx import Document
import csv
from html.parser import HTMLParser


class _HTMLTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        if data.strip():
            self.parts.append(data.strip())

    def text(self):
        return "\n".join(self.parts)


def load_pdf(file_path):
    reader = PdfReader(file_path)

    pages = []

    for page in reader.pages:
        text = page.extract_text() or ""

        if text.strip():
            pages.append(text.strip())

    return "\n".join(pages).strip()


def load_docx(file_path):
    document = Document(file_path)

    paragraphs = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            paragraphs.append(text)

    return "\n".join(paragraphs).strip()


def load_text(file_path):
    return Path(file_path).read_text(
        encoding="utf-8",
        errors="ignore"
    ).strip()


def load_html(file_path):
    parser = _HTMLTextParser()

    html = Path(file_path).read_text(
        encoding="utf-8",
        errors="ignore"
    )

    parser.feed(html)

    return parser.text().strip()


def load_csv(file_path):
    rows = []

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="ignore",
        newline=""
    ) as file:

        reader = csv.reader(file)

        for row in reader:
            cleaned_row = [
                cell.strip()
                for cell in row
            ]

            rows.append(
                " | ".join(cleaned_row)
            )

    return "\n".join(rows).strip()


def load_document(file_path):
    path = Path(file_path)

    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".txt": load_text,
        ".html": load_html,
        ".htm": load_html,
        ".csv": load_csv,
    }

    extension = path.suffix.lower()

    if extension not in loaders:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            "Supported formats: PDF, DOCX, HTML, CSV, TXT."
        )

    text = loaders[extension](path)

    if not text.strip():
        raise ValueError(
            f"No readable text was found in: {path.name}"
        )

    return text