import faiss
import numpy as np

class FaissRetrieverDB:
    def __init__(self, embedding_model):
        """
        Initialize Retriever by putting Embedding inside.
        embedding_model: Instance of class SnowflakeArcticXS created
        """
        self.embedder = embedding_model
        self.dimension = embedding_model.dimension
        
        # Initialize structure index FAISS
        self.index = faiss.IndexFlatL2(self.dimension) # Exact Search 
        # Documents store: Content + Metadata
        self.documents_store = []

    def add_documents(self, documents: list, metadatas: list):
        """
        Add raw documents. Retriever calls model change to vector then save.
        """
        if len(documents) != len(metadatas):
            raise ValueError("Number of documents and metadatas should be the same!")
            
        # Embed documents
        embeddings = self.embedder.embed_documents(documents)
        
        # Add vector into FAISS
        self.index.add(embeddings)
        
        # Add raw documents and metadata into store
        for doc, meta in zip(documents, metadatas):
            self.documents_store.append({
                "content": doc,
                "metadata": meta
            })
        print(f"-> [Retriever DB]: Embed and save {len(documents)} documents sucessfully.")

    def retrieve(self, query_text: str, k: int = 3):
        # Embed query to vector
        query_vector = self.embedder.embed_query(query_text)
        
        # Search vector's distances in FAISS
        distances, indices = self.index.search(query_vector, k)
        
        # Package output
        retrieved_results = []
        for i in range(k):
            idx = indices[0][i]
            dist = distances[0][i]
            
            if idx < len(self.documents_store):
                match_item = self.documents_store[idx]
                retrieved_results.append({
                    "content": match_item["content"],
                    "metadata": match_item["metadata"],
                    "distance": float(dist)
                })
        return retrieved_results