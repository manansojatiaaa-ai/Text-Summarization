import PyPDF2
import io

class PDFExtractor:
    def extract_text_from_pdf(self, pdf_file):
        """Extract text content from a PDF file."""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text()
            
            return text.strip()
        
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def get_pdf_info(self, pdf_file):
        """Get metadata information about the PDF."""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            info = {
                'num_pages': len(pdf_reader.pages),
                'metadata': pdf_reader.metadata
            }
            
            return info
        
        except Exception as e:
            raise Exception(f"Error getting PDF info: {str(e)}")
