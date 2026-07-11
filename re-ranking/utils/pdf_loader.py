from pypdf import PdfReader

class PDFLoader:
    def load(self, pdf_file):
        reader=PdfReader(pdf_file)
        pages=[]
        
        for page_number, page in enumerate(reader.pages):
            text=page.extract_text()
            if text:
                pages.append(
                    {
                        "page":page_number+1,
                        "text":text
                    }
                )
                
        return pages