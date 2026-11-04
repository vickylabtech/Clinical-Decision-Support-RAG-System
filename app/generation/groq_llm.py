import os

from dotenv import load_dotenv
from groq import Groq


load_dotenv()


class GroqLLM:
    """
    Handles communication with the Groq LLM.
    """

    def __init__(
        self,
        model: str = "qwen/qwen3.8-27b"
    ):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found in environment variables."
            )

        self.client = Groq(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:

        response = self.client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model=self.model,
            temperature=0
        )

        return response.choices[0].message.content


if __name__ == "__main__":

    llm = GroqLLM()

    response = llm.generate(
        "is there any scope for RAG , AI agent and ML in healthcare sector and can i get job it ?"
    )

    print("\nLLM Response:")
    print(response)

def generate_grounded_answer(
    self,
    question: str,
    context: str
) -> str:

    prompt = f"""
You are a clinical information assistant.

Answer the user's question using ONLY the provided context.

Rules:
- Do not use your own medical knowledge.
- Do not guess or infer information that is not explicitly supported.
- If the answer cannot be found in the context, say:
  "The information is not available in the provided document."
- Keep the answer concise and clinically clear.
- Include the relevant source section and page number when available.

Context:
{context}

Question:
{question}
"""

    return self.generate(prompt)