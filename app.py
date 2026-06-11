import sys
import shutil
from pathlib import Path

# Añadir el directorio src al path para importar los módulos
sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
from ingestor import TicketIngestor
from retriever import TicketRetriever
from assistant import RAGAssistant


# Configuración de la página
st.set_page_config(
    page_title="Invoice RAG Assistant",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS para diseño moderno
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #64748b;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #3b82f6;
        color: white;
    }
    .assistant-message {
        background-color: #f1f5f9;
        color: #1e293b;
    }
    .stButton>button {
        background-color: #3b82f6;
        color: white;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #2563eb;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Inicializa el estado de la sesión."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "ingestor" not in st.session_state:
        st.session_state.ingestor = None
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "assistant" not in st.session_state:
        st.session_state.assistant = None
    if "initialized" not in st.session_state:
        st.session_state.initialized = False
    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []


def initialize_system():
    """Inicializa el sistema RAG."""
    try:
        with st.spinner("Inicializando sistema..."):
            # Rutas
            tickets_dir = Path(__file__).parent / "data" / "tickets"
            chroma_persist_dir = Path(__file__).parent / "chroma_db"
            
            # Inicializar componentes
            ingestor = TicketIngestor(
                tickets_dir=str(tickets_dir),
                chroma_persist_dir=str(chroma_persist_dir)
            )
            ingestor.ingest()
            
            retriever = TicketRetriever(chroma_persist_dir=str(chroma_persist_dir))
            assistant = RAGAssistant()
            
            # Guardar en estado de sesión
            st.session_state.ingestor = ingestor
            st.session_state.retriever = retriever
            st.session_state.assistant = assistant
            st.session_state.initialized = True
            
            return True
    except Exception as e:
        st.error(f"Error al inicializar el sistema: {e}")
        return False


def reindex_system():
    """Reindexa el sistema después de subir nuevos archivos."""
    try:
        with st.spinner("Reindexando tickets..."):
            # Cerrar conexiones existentes si las hay
            if st.session_state.get("retriever"):
                try:
                    del st.session_state.retriever
                except:
                    pass
            
            # Borrar colección existente de ChromaDB
            chroma_persist_dir = Path(__file__).parent / "chroma_db"
            if chroma_persist_dir.exists():
                try:
                    # Intentar borrar la carpeta chroma_db
                    import shutil
                    import time
                    shutil.rmtree(chroma_persist_dir)
                    time.sleep(1)  # Esperar un momento para asegurar que se liberen los locks
                except Exception as e:
                    # Si falla, intentar borrar solo la colección
                    try:
                        from langchain_community.vectorstores import Chroma
                        from langchain_community.embeddings import HuggingFaceEmbeddings
                        embeddings = HuggingFaceEmbeddings(
                            model_name="sentence-transformers/all-MiniLM-L6-v2"
                        )
                        vectorstore = Chroma(
                            collection_name="tickets",
                            embedding_function=embeddings,
                            persist_directory=str(chroma_persist_dir)
                        )
                        vectorstore._collection.delete()
                    except:
                        pass
            
            # Reindexar
            tickets_dir = Path(__file__).parent / "data" / "tickets"
            ingestor = TicketIngestor(
                tickets_dir=str(tickets_dir),
                chroma_persist_dir=str(chroma_persist_dir)
            )
            ingestor.ingest()
            
            # Actualizar retriever
            retriever = TicketRetriever(chroma_persist_dir=str(chroma_persist_dir))
            st.session_state.retriever = retriever
            st.session_state.ingestor = ingestor
            
            return True
    except Exception as e:
        st.error(f"Error al reindexar: {e}")
        return False


def save_uploaded_file(uploaded_file):
    """Guarda un archivo subido en la carpeta tickets."""
    try:
        tickets_dir = Path(__file__).parent / "data" / "tickets"
        tickets_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = tickets_dir / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        return file_path
    except Exception as e:
        st.error(f"Error al guardar el archivo: {e}")
        return None


def list_ticket_files():
    """Lista los archivos en la carpeta tickets."""
    tickets_dir = Path(__file__).parent / "data" / "tickets"
    if not tickets_dir.exists():
        return []
    
    files = []
    for file_path in tickets_dir.glob("*"):
        if file_path.is_file():
            files.append(file_path.name)
    return sorted(files)


def render_sidebar():
    """Renderiza la barra lateral."""
    with st.sidebar:
        st.title("🧾 Invoice RAG")
        st.markdown("---")
        
        # Subida de archivos
        st.markdown("### 📤 Subir Tickets")
        uploaded_files = st.file_uploader(
            "Sube tus tickets (TXT, PDF, PNG, JPG, JPEG)",
            type=["txt", "pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            if st.button("💾 Guardar Archivos", type="primary", use_container_width=True):
                saved_count = 0
                for uploaded_file in uploaded_files:
                    if save_uploaded_file(uploaded_file):
                        saved_count += 1
                        st.session_state.uploaded_files.append(uploaded_file.name)
                
                if saved_count > 0:
                    st.success(f"✅ {saved_count} archivo(s) guardado(s)")
                    st.info("🔄 Haz clic en 'Reindexar' para procesar los nuevos archivos")
                st.rerun()
        
        st.markdown("---")
        
        # Reindexar
        st.markdown("### 🔄 Reindexar")
        if st.button("🔄 Reindexar Tickets", use_container_width=True):
            if reindex_system():
                st.success("✅ Sistema reindexado correctamente")
                st.rerun()
        
        st.markdown("---")
        
        # Lista de archivos
        st.markdown("### 📁 Archivos Actuales")
        current_files = list_ticket_files()
        if current_files:
            for file_name in current_files:
                st.text(f"📄 {file_name}")
        else:
            st.text("No hay archivos")
        
        st.markdown("---")
        
        st.markdown("### 📊 Información")
        st.markdown("""
        Este asistente te permite hacer preguntas en lenguaje natural sobre tus tickets de supermercado.
        
        **Formatos soportados:**
        - 📄 TXT
        - 📑 PDF
        - 🖼️ PNG, JPG, JPEG
        """)
        
        st.markdown("---")
        
        st.markdown("### 💡 Ejemplos de preguntas")
        examples = [
            "¿cuánto gasté en lácteos?",
            "¿qué compré el día 8 de junio?",
            "¿cuál fue el total de la compra del 15 de junio?",
            "¿qué productos de limpieza compré?",
            "¿cuánto costaron las manzanas?",
        ]
        
        for example in examples:
            if st.button(example, key=example, use_container_width=True):
                st.session_state.input_question = example
        
        st.markdown("---")
        
        st.markdown("### ⚙️ Estado del sistema")
        if st.session_state.initialized:
            st.success("✅ Sistema inicializado")
        else:
            st.warning("⏳ Sistema no inicializado")
        
        st.markdown("---")
        
        st.markdown("### 🔄 Acciones")
        if st.button("Limpiar conversación", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def render_chat():
    """Renderiza la interfaz de chat."""
    st.markdown('<div class="main-header">🧾 Asistente de Tickets</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Haz preguntas sobre tus tickets de supermercado</div>', unsafe_allow_html=True)
    
    # Mostrar historial de mensajes
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Input del usuario
    if prompt := st.chat_input("Escribe tu pregunta aquí..."):
        # Añadir mensaje del usuario al historial
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Procesar la pregunta
        if not st.session_state.initialized:
            with st.chat_message("assistant"):
                st.error("El sistema no está inicializado. Por favor, inicializa el sistema desde la barra lateral.")
            st.session_state.messages.append({
                "role": "assistant",
                "content": "El sistema no está inicializado. Por favor, inicializa el sistema desde la barra lateral."
            })
        else:
            with st.chat_message("assistant"):
                with st.spinner("Buscando información y generando respuesta..."):
                    try:
                        # Recuperar fragmentos relevantes
                        context_chunks = st.session_state.retriever.retrieve(prompt, k=3)
                        
                        # Generar respuesta
                        answer = st.session_state.assistant.answer(prompt, context_chunks)
                        
                        st.markdown(answer)
                        
                        # Añadir respuesta al historial
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                    except ConnectionError as e:
                        error_msg = f"Error de conexión: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})
                    
                    except Exception as e:
                        error_msg = f"Error inesperado: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})


def main():
    """Función principal de la aplicación."""
    initialize_session_state()
    
    # Layout
    col1, col2 = st.columns([1, 4])
    
    with col1:
        render_sidebar()
    
    with col2:
        # Inicializar sistema si no está inicializado
        if not st.session_state.initialized:
            with st.container():
                st.info("👋 Bienvenido al Asistente de Tickets. Haz clic en el botón de abajo para inicializar el sistema.")
                if st.button("🚀 Inicializar Sistema", type="primary", use_container_width=True):
                    if initialize_system():
                        st.success("✅ Sistema inicializado correctamente")
                        st.rerun()
        else:
            render_chat()


if __name__ == "__main__":
    main()
