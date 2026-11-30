from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class ResumeParsingError(ValueError):
    """Raised when an uploaded resume cannot be read as supported text."""


def _sanitize_unicode(text: str) -> str:
    """Repair isolated UTF-16 surrogate code points returned by malformed PDFs."""
    return text.encode("utf-16", errors="surrogatepass").decode(
        "utf-16",
        errors="replace",
    )


def extract_resume_text(filename: str, content: bytes) -> str:
    """Extract text from a PDF or UTF-8 TXT resume."""
    if not content:
        raise ResumeParsingError("The uploaded file is empty.")

    extension = Path(filename).suffix.lower()
    if extension == ".txt":
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ResumeParsingError(
                "The TXT file must use UTF-8 text encoding."
            ) from error
    elif extension == ".pdf":
        try:
            reader = PdfReader(BytesIO(content), strict=False)
            if reader.is_encrypted and not reader.decrypt(""):
                raise ResumeParsingError(
                    "This PDF is password-protected and cannot be opened."
                )
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except ResumeParsingError:
            raise
        except (PdfReadError, OSError, ValueError) as error:
            raise ResumeParsingError(
                "This PDF is damaged or could not be read."
            ) from error
    else:
        raise ResumeParsingError("Upload a PDF or TXT resume.")

    text = _sanitize_unicode(text).strip()
    if not text or not any(character.isalnum() for character in text):
        if extension == ".pdf":
            raise ResumeParsingError(
                "No selectable text was found in this PDF. Scanned PDFs need OCR, "
                "which this app does not currently include."
            )
        raise ResumeParsingError(
            "The uploaded file does not contain readable resume text."
        )

    return text
