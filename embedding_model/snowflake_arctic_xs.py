import numpy as np
from sentence_transformers import SentenceTransformer

class SnowflakeArcticXS:
    def __init__(self):
        self.model = SentenceTransformer("Snowflake/snowflake-arctic-embed-xs")
        self.dimension = 384 

    def embed_documents(self, documents: list) -> np.ndarray:
        """Embed list of papers/ documents (Add prefix passage:)"""
        processed_docs = [f"passage: {doc}" for doc in documents]
        embeddings = self.model.encode(processed_docs)
        return np.array(embeddings).astype('float32')

    def embed_query(self, query: str) -> np.ndarray:
        """Embed user's question (Add prefix query:)"""
        processed_query = f"query: {query}"
        # model.encode requires a list of query, then they take the first query
        embedding = self.model.encode([processed_query])
        return np.array(embedding).astype('float32')