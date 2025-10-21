import fitz  # PyMuPDF
import re

def extract_resume_details(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()

    # === Email ===
    email_match = re.findall(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text)
    email = email_match[0] if email_match else "Not found"

    # === Date of Birth (DOB) ===
    dob_match = re.findall(
        r"(?:dob|date of birth)[:\s]*((?:\d{1,2}[-/th\s\.]*)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)?[-/\s\.]?\d{2,4})",
        text, re.IGNORECASE
    )
    dob = dob_match[0] if dob_match else "Not found"

    # === Name (Assume it's the first non-empty line) ===
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    name = lines[0] if lines else "Not found"

    return {
        "name": name,
        "email": email,
        "dob": dob
    }

# Optional test
if __name__ == "__main__":
    details = extract_resume_details("resume.pdf")
    for k, v in details.items():
        print(f"{k.capitalize()}: {v}")
