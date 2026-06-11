import sys
from pathlib import Path

# Añadir el directorio src al path para importar los módulos
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ingestor import TicketIngestor
from retriever import TicketRetriever
from assistant import RAGAssistant


def main():
    """Punto de entrada del asistente RAG."""
    print("=" * 60)
    print("  ASISTENTE RAG - ANÁLISIS DE TICKETS DE SUPERMERCADO")
    print("=" * 60)
    print()
    
    # Rutas
    tickets_dir = Path(__file__).parent / "data" / "tickets"
    chroma_persist_dir = Path(__file__).parent / "chroma_db"
    
    try:
        # Paso 1: Ingestar los tickets (solo si no están indexados)
        ingestor = TicketIngestor(
            tickets_dir=str(tickets_dir),
            chroma_persist_dir=str(chroma_persist_dir)
        )
        ingestor.ingest()
        print()
        
        # Paso 2: Inicializar el retriever
        retriever = TicketRetriever(chroma_persist_dir=str(chroma_persist_dir))
        
        # Paso 3: Inicializar el asistente
        assistant = RAGAssistant()
        
        print("Sistema listo. Puedes hacer preguntas sobre tus tickets.")
        print("Escribe 'salir' para terminar.")
        print("-" * 60)
        
        # Loop de preguntas
        while True:
            print()
            question = input("Tu pregunta: ").strip()
            
            if question.lower() == "salir":
                print("¡Hasta luego!")
                break
            
            if not question:
                print("Por favor, escribe una pregunta.")
                continue
            
            try:
                # Recuperar fragmentos relevantes
                print("Buscando información relevante...")
                context_chunks = retriever.retrieve(question, k=3)
                
                # Generar respuesta
                print("Generando respuesta...")
                answer = assistant.answer(question, context_chunks)
                
                print()
                print("RESPUESTA:")
                print("-" * 60)
                print(answer)
                print("-" * 60)
                
            except ConnectionError as e:
                print(f"Error de conexión: {e}")
            except Exception as e:
                print(f"Error inesperado: {e}")
    
    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Error al inicializar el sistema: {e}")


if __name__ == "__main__":
    main()
