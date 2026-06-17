from embedding_model.snowflake_arctic_xs import SnowflakeArcticXS
from vectordb.faiss import FaissRetrieverDB 

# Initialize embedding model
embedder = SnowflakeArcticXS()

# Call an retriever instance
retriever = FaissRetrieverDB(embedding_model=embedder)

# Add raw documents + metadata
articles = ["Văn bản đoạn 1...", "Văn bản đoạn 2..."]
metadatas = [{"title": "Bài báo A", "pdf_url": "..."}, {"title": "Bài báo B", "pdf_url": "..."}]
retriever.add_documents(articles, metadatas)

# Retrieve stuff
user_query = "GenGO Ultra hoạt động thế nào?"
matched_results = retriever.retrieve(user_query, k=2) 