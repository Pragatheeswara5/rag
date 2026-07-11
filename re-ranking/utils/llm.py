from groq import Groq

from config import (GROQ_API_KEY, LLM_MODEL)

class LLM:
    def __init__(self):
        self.client=Groq(
            api_key=GROQ_API_KEY
        )
        
    def generate(self, question, context):
        prompt=f"""
            You are a helpful AI assistant.
            
            Answer only using the provided context.
            
            If the answer cannot be found reply with:
            "I could not find with that information"
            
            Context:
            {context}

            Question:
            {question}
        """
        
        response=(
            self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {
                        "role":"user",
                        "content":prompt
                    }
                ]
            )
        )
        
        return response.choices[0].message.content