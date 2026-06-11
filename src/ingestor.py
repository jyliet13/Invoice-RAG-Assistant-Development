import os
from pathlib import Path
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from pypdf import PdfReader
from PIL import Image
import pytesseract


class TicketIngestor:
    """Carga y trocea los tickets de supermercado, los indexa en ChromaDB."""
    
    def __init__(self, tickets_dir: str, chroma_persist_dir: str = "./chroma_db"):
        self.tickets_dir = Path(tickets_dir)
        self.chroma_persist_dir = Path(chroma_persist_dir)
        self.collection_name = "tickets"
        
        # Configurar ruta de Tesseract (desde variable de entorno o ruta por defecto)
        tesseract_path = os.getenv("TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if Path(tesseract_path).exists():
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        else:
            print(f"Advertencia: Tesseract no encontrado en {tesseract_path}")
        
        # Configurar ruta de tessdata para datos de lenguaje
        tessdata_dir = Path(__file__).parent.parent / "tessdata"
        if tessdata_dir.exists():
            os.environ['TESSDATA_PREFIX'] = str(tessdata_dir)
        
        # Configurar embeddings gratuitos de HuggingFace
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Configurar el text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50,
            length_function=len,
        )
    
    def extract_text_from_pdf(self, file_path: Path) -> str:
        """Extrae texto de un archivo PDF."""
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    
    def extract_text_from_image(self, file_path: Path) -> str:
        """Extrae texto de una imagen usando OCR (Tesseract)."""
        try:
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image, lang='spa')
            return text
        except Exception as e:
            print(f"Error al procesar imagen {file_path.name}: {e}")
            return ""
    
    def load_tickets(self) -> List[str]:
        """Carga todos los archivos .txt, .pdf, .png, .jpg, .jpeg del directorio de tickets."""
        tickets = []
        
        # Cargar archivos .txt
        for file_path in self.tickets_dir.glob("*.txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                tickets.append(f.read())
                print(f"  - Cargado: {file_path.name}")
        
        # Cargar archivos .pdf
        for file_path in self.tickets_dir.glob("*.pdf"):
            text = self.extract_text_from_pdf(file_path)
            if text.strip():
                tickets.append(text)
                print(f"  - Cargado: {file_path.name}")
        
        # Cargar archivos de imagen (.png, .jpg, .jpeg)
        image_extensions = ["*.png", "*.jpg", "*.jpeg"]
        for ext in image_extensions:
            for file_path in self.tickets_dir.glob(ext):
                text = self.extract_text_from_image(file_path)
                if text.strip():
                    tickets.append(text)
                    print(f"  - Cargado: {file_path.name}")
        
        return tickets
    
    def is_collection_empty(self) -> bool:
        """Verifica si la colección ya tiene documentos indexados."""
        try:
            # Intentar cargar la colección existente
            vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.chroma_persist_dir)
            )
            # Verificar si hay documentos
            collection_count = vectorstore._collection.count()
            return collection_count == 0
        except Exception:
            # Si no existe, crear nueva
            return True
    
    def ingest(self) -> Chroma:
        """Indexa los tickets en ChromaDB si no están ya indexados."""
        print("Verificando si los tickets ya están indexados...")
        
        if not self.is_collection_empty():
            print("Los tickets ya están indexados. Saltando ingestión.")
            # Cargar la colección existente
            vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.chroma_persist_dir)
            )
            return vectorstore
        
        print("Iniciando ingestión de tickets...")
        
        # Cargar tickets
        tickets = self.load_tickets()
        print(f"Se encontraron {len(tickets)} tickets para procesar.")
        
        if not tickets:
            raise ValueError("No se encontraron tickets en el directorio data/tickets/")
        
        # Trocear todos los tickets
        all_chunks = []
        for ticket in tickets:
            chunks = self.text_splitter.split_text(ticket)
            all_chunks.extend(chunks)
        
        print(f"Se generaron {len(all_chunks)} fragmentos.")
        
        # Crear y persistir en ChromaDB
        vectorstore = Chroma.from_texts(
            texts=all_chunks,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=str(self.chroma_persist_dir)
        )
        
        print("Ingestión completada. Datos guardados en ChromaDB.")
        return vectorstore
