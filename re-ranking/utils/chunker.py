from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

class Chunker:
    
    def __init__(self):
        
        self.chunk_size=CHUNK_SIZE
        self.overlap=CHUNK_OVERLAP
        
    def chunk_pages(self, pages):
        chunks=[]
        for page in pages:
            text=page["text"]
            start=0
            while start<len(text):
                end=start+self.chunk_size    
                chunk=text[start:end]
                
                chunks.append(
                    {
                        "text":chunk,
                        "metadata":{
                            "page":page["page"]
                        }
                    }
                )
                
                start+=(
                    self.chunk_size - self.overlap
                )
        
        return chunks