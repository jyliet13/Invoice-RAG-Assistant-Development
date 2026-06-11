# Invoice RAG Assistant

Asistente RAG (Retrieval-Augmented Generation) que permite hacer preguntas en lenguaje natural sobre tickets de compra de supermercado. El sistema indexa los tickets y responde preguntas como "¿cuánto gasté en lácteos?" o "¿qué compré el día 3?".

## Caso de Uso

Este proyecto es ideal para:
- Analizar gastos de supermercado de forma conversacional
- Consultar compras históricas sin revisar tickets físicos
- Identificar patrones de consumo por categorías (lácteos, frutas, carnes, limpieza)
- Obtener resúmenes de compras por fecha

## Arquitectura RAG

El sistema sigue una arquitectura RAG estándar:

1. **Ingestión**: Los tickets de texto se trocean en fragmentos (chunks) usando `RecursiveCharacterTextSplitter`
2. **Embeddings**: Cada fragmento se convierte en un vector numérico usando el modelo gratuito de HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
3. **Almacenamiento**: Los vectores se guardan en ChromaDB, una base de datos vectorial local
4. **Recuperación**: Cuando el usuario hace una pregunta, se busca en ChromaDB los fragmentos más similares (similitud coseno)
5. **Generación**: Los fragmentos recuperados se usan como contexto para que el LLM (DeepSeek vía OpenRouter) genere una respuesta precisa

## Instalación

### Requisitos Previos

- Python 3.10 o superior
- pip (gestor de paquetes de Python)
- **Tesseract OCR** (requerido para procesar imágenes):
  - Windows: Descarga e instala desde [https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
  - Asegúrate de añadir Tesseract al PATH durante la instalación
  - Linux: `sudo apt-get install tesseract-ocr` (y `tesseract-ocr-spa` para español)
  - Mac: `brew install tesseract`

### Pasos de Instalación

1. **Clona o navega al directorio del proyecto**:
   ```bash
   cd invoice-rag-assistant
   ```

2. **Crea un entorno virtual (recomendado)**:
   ```bash
   python -m venv venv
   ```

3. **Activa el entorno virtual**:
   
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. **Instala las dependencias**:
   ```bash
   pip install -r requirements.txt
   ```

## Configuración

### Obtener la API Key de OpenRouter

1. Ve a [https://openrouter.ai](https://openrouter.ai)
2. Regístrate gratuitamente (no requiere tarjeta de crédito)
3. Navega a [https://openrouter.ai/keys](https://openrouter.ai/keys)
4. Crea una nueva API key
5. Copia la key (empieza con `sk-or-v1-`)

### Crear el archivo .env

1. Copia el archivo de ejemplo:
   ```bash
   cp .env.example .env
   ```

2. Edita `.env` y reemplaza `sk-or-v1-tu-api-key-aqui` con tu API key real:
   ```
   OPENROUTER_API_KEY=sk-or-v1-tu-api-key-real
   ```

## Uso

### Datos de Prueba

El proyecto incluye 3 tickets de ejemplo en `data/tickets/`:
- `ticket_01_06_2025.txt` - Compra de lácteos (01/06/2025)
- `ticket_08_06_2025.txt` - Compra de frutas y carnes (08/06/2025)
- `ticket_15_06_2025.txt` - Compra de limpieza y otros (15/06/2025)

Puedes añadir tus propios tickets en los siguientes formatos en la carpeta `data/tickets/`:
- **.txt** - Archivos de texto plano
- **.pdf** - Documentos PDF (se extrae el texto automáticamente)
- **.png, .jpg, .jpeg** - Imágenes de tickets (se usa OCR para extraer el texto)

### Ejecutar el Asistente

Tienes dos opciones para usar el asistente:

#### Opción 1 - Interfaz Web (Streamlit) - Recomendado

```bash
streamlit run app.py
```

Esto abrirá una interfaz web moderna en tu navegador (normalmente en http://localhost:8501). La interfaz incluye:
- Chat interactivo con historial de conversación
- Barra lateral con ejemplos de preguntas
- Diseño moderno y responsivo
- Indicadores de carga en tiempo real

#### Opción 2 - Línea de Comandos

```bash
python main.py
```

La primera ejecución indexará los tickets en ChromaDB (esto puede tardar unos segundos al descargar el modelo de embeddings). Las ejecuciones posteriores usarán los datos ya indexados.

### Ejemplos de Preguntas

Una vez iniciado el asistente, puedes hacer preguntas como:

- "¿cuánto gasté en lácteos?"
- "¿qué compré el día 8 de junio?"
- "¿cuál fue el total de la compra del 15 de junio?"
- "¿qué productos de limpieza compré?"
- "¿cuánto costaron las manzanas?"
- "¿cuántos huevos compré?"
- "¿cuál fue el ticket más caro?"
- "¿qué compré el 1 de junio?"

Para salir, escribe `salir`.

## Estructura del Proyecto

```
invoice-rag-assistant/
├── data/
│   └── tickets/              # Tickets de supermercado (.txt, .pdf, .png, .jpg, .jpeg)
├── src/
│   ├── ingestor.py           # Carga, trocea e indexa tickets en ChromaDB
│   ├── retriever.py          # Busca fragmentos relevantes en ChromaDB
│   └── assistant.py          # Construye prompt y llama al LLM via OpenRouter
├── chroma_db/                # Base de datos vectorial (se crea automáticamente)
├── main.py                   # Punto de entrada, loop de preguntas por consola
├── app.py                    # Interfaz web con Streamlit
├── requirements.txt          # Dependencias con versiones fijas
├── .env.example              # Plantilla para variables de entorno
└── README.md                 # Este archivo
```

## Stack Tecnológico

- **Python 3.10+**: Lenguaje de programación
- **LangChain**: Framework para aplicaciones RAG
  - `langchain`: Core
  - `langchain-community`: Integraciones comunitarias (ChromaDB, HuggingFace)
  - `langchain-openai`: Cliente OpenAI compatible con OpenRouter
- **ChromaDB**: Base de datos vectorial local para almacenar embeddings
- **HuggingFace Embeddings**: Modelo `sentence-transformers/all-MiniLM-L6-v2` (gratuito, local)
- **OpenRouter**: Proveedor LLM gratuito (sin tarjeta de crédito)
  - Modelo: `openai/gpt-oss-20b:free`
- **python-dotenv**: Gestión de variables de entorno
- **pypdf**: Extracción de texto de archivos PDF
- **pytesseract**: OCR para extraer texto de imágenes
- **Pillow**: Manejo de imágenes para OCR
- **Streamlit**: Framework para interfaz web moderna

## Notas Importantes

- Los embeddings se generan localmente con HuggingFace, por lo que la primera ejecución descargará el modelo (~80MB)
- ChromaDB guarda los vectores en la carpeta `chroma_db/` (puedes borrarla para reindexar)
- El sistema verifica si ya hay datos indexados antes de reindexar
- Si la información no está en los tickets, el asistente indicará explícitamente que no la encontró
- Para procesar imágenes con OCR, necesitas tener Tesseract instalado y configurado correctamente en tu sistema
- La calidad del OCR depende de la claridad de la imagen; usa fotos bien iluminadas y enfocadas para mejores resultados

## Licencia

Este proyecto es de código abierto y está disponible para uso educativo y personal.
