import pypdf

def extract_text(pdf_path, output_path):
    try:
        reader = pypdf.PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Successfully wrote text to {output_path}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    pdf_path = r"c:\Users\LEES\RED\PARIS\anti\gust\aies-AIES-D-24-0047.1.pdf"
    output_path = r"c:\Users\LEES\RED\PARIS\anti\gust\extracted_text.txt"
    extract_text(pdf_path, output_path)
