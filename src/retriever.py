from typing import List

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


class TicketRetriever:
    """Busca fragmentos relevantes en ChromaDB."""
    
    def __init__(self, chroma_persist_dir: str = "./chroma_db"):
        self.chroma_persist_dir = chroma_persist_dir
        self.collection_name = "tickets"
        
        # Configurar embeddings (deben ser los mismos que en ingestor)
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Cargar la colección
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.chroma_persist_dir
        )
    
    def retrieve(self, query: str, k: int = 3) -> List[str]:
        """
        Busca los k fragmentos más relevantes para la query.
        
        Args:
            query: Pregunta del usuario
            k: Número de fragmentos a recuperar (default: 3)
        
        Returns:
            Lista de fragmentos de texto relevantes
        """
        results = self.vectorstore.similarity_search(query, k=k)
        return [doc.page_content for doc in results]
