import fitz  # PyMuPDF
from PIL import Image
import io
import os

def extract_photo_from_pdf(pdf_path, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = fitz.open(pdf_path)

    for page_index in range(len(doc)):
        images = doc.get_page_images(page_index)
        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]

            # ✅ Remove old image if it exists
            if os.path.exists(output_path):
                os.remove(output_path)

            # Convert and save as JPG regardless of original format
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image.save(output_path, format="JPEG")

            print(f"✅ Extracted and saved image to {output_path}")
            return True

    print("❌ No image found in PDF.")
    return False

# Optional test
if __name__ == "__main__":
    extract_photo_from_pdf("resume.pdf", "images/resume_image.jpg")
