import os
from typing import List

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage


class RAGAssistant:
    """Construye el prompt y llama al LLM via OpenRouter."""
    
    SYSTEM_PROMPT = (
        "Eres un asistente de análisis de gastos del hogar. Responde ÚNICAMENTE "
        "basándote en los fragmentos de tickets de supermercado proporcionados como "
        "contexto. Si la información no está en el contexto, di exactamente: "
        "'No encontré esa información en los tickets disponibles.' "
        "Responde siempre en español. Sé preciso con los números y fechas."
    )
    
    def __init__(self):
        # Cargar variables de entorno
        load_dotenv()
        
        # Obtener API key de OpenRouter
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY no encontrada. "
                "Crea un archivo .env con la variable OPENROUTER_API_KEY."
            )
        
        # Configurar el LLM con OpenRouter
        self.llm = ChatOpenAI(
            model="openai/gpt-oss-20b:free",
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            temperature=0.0,
        )
    
    def answer(self, question: str, context_chunks: List[str]) -> str:
        """
        Genera una respuesta basada en los fragmentos de contexto.
        
        Args:
            question: Pregunta del usuario
            context_chunks: Fragmentos relevantes de los tickets
        
        Returns:
            Respuesta generada por el LLM
        """
        # Construir el contexto concatenando los fragmentos
        context = "\n\n---\n\n".join(context_chunks)
        
        # Construir el prompt
        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(
                content=f"Contexto de los tickets:\n{context}\n\n"
                       f"Pregunta: {question}"
            )
        ]
        
        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            raise ConnectionError(
                f"Error al conectar con OpenRouter: {e}. "
                "Verifica tu conexión y la API key."
            )
