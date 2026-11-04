from app.ingestion.chunk_validator import ChunkValidator


class ChunkingAgent:
    """
    Coordinates chunk validation.

    The agent receives candidate chunks from the deterministic
    chunker and uses the ChunkValidator to evaluate them.
    """

    def __init__(self):
        self.validator = ChunkValidator()

    def process_chunks(self, chunks):
        """
        Validate all candidate chunks and return their decisions.
        """

        results = []

        for chunk in chunks:

            result = self.validator.validate(chunk)

            results.append({
                "chunk_id": chunk.chunk_id,
                "decision": result
            })

        return results