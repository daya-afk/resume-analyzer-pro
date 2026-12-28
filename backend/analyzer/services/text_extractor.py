"""Extract plain text from PDF, DOCX and TXT resumes."""
import io

import pypdf

try:
    from docx import Document
except ImportError:  # pragma: no cover
    Document = None


def extract_text(filename: str, raw: bytes) -> str:
    name = (filename or "").lower()
    if not raw:
        raise ValueError("The uploaded file is empty.")

    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="ignore").strip()

    if name.endswith(".pdf"):
        try:
            reader = pypdf.PdfReader(io.BytesIO(raw))
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception:
                    raise ValueError("This PDF is password-protected. Remove the password and try again.")
            pages = []
            for page in reader.pages:
                try:
                    pages.append(page.extract_text() or "")
                except Exception:
                    pages.append("")  # skip unreadable page, keep going
            return "\n".join(pages).strip()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed to read PDF: {exc}")

    if name.endswith(".docx"):
        if Document is None:
            raise RuntimeError("DOCX support needs python-docx (pip install python-docx).")
        try:
            doc = Document(io.BytesIO(raw))
        except Exception as exc:
            raise ValueError(f"Failed to read DOCX: {exc}")
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:  # resumes often keep skills inside tables
            for row in table.rows:
                for cell in row.cells:
                    parts.append(cell.text)
        return "\n".join(parts).strip()

    if name.endswith(".doc"):
        raise ValueError("Old .doc files are not supported. Save as .docx or PDF.")
    raise ValueError("Unsupported file type. Upload a PDF, DOCX or TXT file.")
