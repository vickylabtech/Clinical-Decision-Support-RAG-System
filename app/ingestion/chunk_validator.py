from transformers import AutoTokenizer, AutoModelForCausalLM
from app.ingestion.chunker import Chunker
from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.text_cleaner import TextCleaner


class ChunkValidator:
    """
    Uses a local LLM to evaluate the quality of a text chunk.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-1.7B"
    ):
        """
        Load the tokenizer and language model.
        """

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name
        )

    def validate(self, chunk) -> str:
        """
        Ask the LLM to evaluate the chunk.
        """
        chunk_context = f"""
        Chunk ID: {chunk.chunk_id}
        Document: {chunk.metadata['document_name']}
        Section: {chunk.metadata['section_number']} {chunk.metadata['section_title']}
        Pages: {chunk.metadata['start_page']}-{chunk.metadata['end_page']}
        Chunk position: {chunk.metadata['chunk_index']} of {chunk.metadata['total_chunks']}
        
        Chunk text:
        {chunk.text}
        """


        prompt = f"""
You are a chunk-quality validator for a healthcare
clinical decision support RAG system.

Your task is to determine whether the candidate chunk is a
GOOD retrieval unit or should be REVIEWED.

Evaluate ONLY the quality of the candidate chunk itself and
the information contained in it.

Check for the following:

1. COHERENCE
   - Is the text understandable and logically connected?

2. CLINICAL MEANING
   - Does the extracted text preserve the clinical meaning
     that is present in the candidate chunk?

3. EXTRACTION CORRUPTION
   - Is there obvious PDF extraction corruption, garbled
     text, severely damaged text, or unreadable content?

4. BAD CHUNK BOUNDARY
   - Does the chunk appear to cut off an important sentence,
     clinical statement, subsection, or other meaningful unit?

5. MIXED TOPICS
   - Does the chunk unnecessarily combine unrelated clinical
     topics or sections?

6. TABLE OR STRUCTURED-DATA CORRUPTION
   - Does a table or other structured information appear
     obviously damaged or ambiguous because of extraction?

7. MEANINGFUL REPETITION
   - Repeated drug names, medical terms, phrases, or sentence
     patterns are NOT a problem when they represent different
     clinical information.
   - Separate indications, conditions, populations, treatments,
     warnings, recommendations, or other distinct information
     may naturally use similar wording.
   - Normal repetition in regulatory or clinical documents
     should be considered acceptable.

IMPORTANT RULES:

A chunk is NOT defective simply because:
- it is only part of a larger PDF
- it is only part of a larger section
- it does not contain the entire document
- it does not contain all surrounding context
- it begins or ends at a normal paragraph boundary
- it contains several related subsections
- it contains repeated clinical terminology
- different indications use similar wording

For example, several separate indications may use wording such
as "Apixaban tablets are indicated...". This is normal clinical
and regulatory language and should NOT cause REVIEW.

Only mark REVIEW when there is clear evidence of an actual
problem with the chunk itself.

Only mark REVIEW for problems such as:
- PDF extraction corruption
- an actually incomplete sentence or clinical statement
- an obviously bad chunk boundary
- unrelated clinical topics unnecessarily combined
- clearly corrupted table or structured information

Do NOT mark REVIEW simply because the chunk is an excerpt
from a larger document.

Do NOT rewrite the chunk.
Do NOT correct the chunk.
Do NOT add or invent medical information.
Do NOT use outside medical knowledge to fill missing information.
Do NOT assume information is missing merely because it exists
outside the candidate chunk.

Use the supplied metadata to understand the chunk's location
within the document.

Your decision must be based on whether this candidate is a
usable retrieval unit for a RAG system.

Return EXACTLY one of these formats:

PASS
Reason: <one short sentence>

OR

REVIEW
Reason: <one short sentence>

Do not output analysis.
Do not output <think> content.
Do not provide multiple reasons.

Candidate chunk:

{chunk_context}
"""

        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False
        )

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=50
        )
        
        input_length = inputs["input_ids"].shape[-1]

        response = self.tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True
        )


        return response.strip()

# test chunk valudator

if __name__ == "__main__":

    from pathlib import Path

    from app.ingestion.pdf_loader import PDFLoader
    from app.ingestion.text_cleaner import TextCleaner
    from app.ingestion.chunker import Chunker

    # -------------------------
    # Load PDF
    # -------------------------

    loader = PDFLoader(
        Path("data/raw/dailymed")
    )

    pages = loader.load_pdf(2)

    # -------------------------
    # Clean text
    # -------------------------

    cleaner = TextCleaner()

    cleaned_pages = cleaner.clean_pages(pages)

    # -------------------------
    # Create chunks
    # -------------------------

    chunker = Chunker()

    sections = chunker.create_sections(
        cleaned_pages
    )

    chunks = chunker.create_chunks(
        sections,
        "Apixaban.pdf"
    )

    print("Total chunks:", len(chunks))

    # -------------------------
    # Create validator
    # -------------------------

    validator = ChunkValidator()

    # -------------------------
    # Test 1: Real chunk
    # -------------------------

    print("\n" + "=" * 60)
    print("TEST 1: REAL CHUNK")
    print("=" * 60)

    real_chunk = chunks[0]

    print("Chunk ID:", real_chunk.chunk_id)

    result = validator.validate(real_chunk)

    print("\nValidator result:")
    print(result)

    # -------------------------
    # Test 2: Broken chunk
    # -------------------------

    print("\n" + "=" * 60)
    print("TEST 2: INTENTIONALLY BROKEN CHUNK")
    print("=" * 60)

    broken_chunk = chunks[0]

    broken_chunk.text = """
    Patients with severe renal impairment should receive
    the recommended dose when clinical
    """

    print("Chunk ID:", broken_chunk.chunk_id)

    result = validator.validate(broken_chunk)

    print("\nValidator result:")
    print(result)