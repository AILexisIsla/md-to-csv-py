import os
import json
import csv
from sentence_transformers import SentenceTransformer
from markdown_it import MarkdownIt
import tkinter as tk
from tkinter import filedialog

# --- CONFIGURACIÓN ---
# ¡CAMBIO IMPORTANTE! Se ha cambiado el modelo a uno que genera embeddings de 1536 dimensiones
# para que coincida con la configuración por defecto de muchas bases de datos vectoriales como Supabase.
# El modelo anterior requería parámetros adicionales, este es más directo de usar.
MODEL_NAME = 'sangmini/msmarco-cotmae-MiniLM-L12_en-ko-ja'
# La dimensión del vector debe coincidir con el modelo.
VECTOR_DIMENSION = 1536

def chunk_markdown(file_path: str) -> list[dict]:
    """
    Analiza un archivo Markdown y lo divide en fragmentos (chunks) basados en los encabezados.
    Cada fragmento contiene el texto bajo un encabezado y los metadatos de su jerarquía.
    """
    print(f"📄 Procesando el archivo: {os.path.basename(file_path)}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    md = MarkdownIt()
    tokens = md.parse(content)
    
    chunks = []
    current_chunk_content = []
    current_headings = {}
    
    for i, token in enumerate(tokens):
        # Si encontramos un nuevo encabezado, guardamos el chunk anterior y empezamos uno nuevo.
        if token.type == 'heading_open':
            # Si ya teníamos contenido, lo guardamos como un chunk
            if current_chunk_content:
                chunks.append({
                    "content": "\n".join(current_chunk_content).strip(),
                    "metadata": {
                        "source": os.path.basename(file_path),
                        **current_headings
                    }
                })
                current_chunk_content = [] # Reiniciamos el contenido

            # Actualizamos la jerarquía de encabezados
            level = int(token.tag[1]) # h1, h2 -> 1, 2
            heading_text = tokens[i+1].content if (i+1 < len(tokens)) else ""
            
            # Limpiamos los encabezados de nivel inferior
            keys_to_clear = [f'h{l}' for l in range(level + 1, 7)]
            for key in keys_to_clear:
                if key in current_headings:
                    del current_headings[key]
            
            current_headings[f'h{level}'] = heading_text

        # Acumulamos el contenido de texto que no sea un encabezado
        elif token.type == 'inline' and tokens[i-1].type not in ['heading_open']:
             if token.content:
                current_chunk_content.append(token.content)

    # Añadimos el último chunk que pueda quedar
    if current_chunk_content:
        chunks.append({
            "content": "\n".join(current_chunk_content).strip(),
            "metadata": {
                "source": os.path.basename(file_path),
                **current_headings
            }
        })

    print(f"   -> Se encontraron {len(chunks)} fragmentos (chunks).")
    return chunks

def generate_embeddings(chunks: list[dict], model: SentenceTransformer) -> list[dict]:
    """Genera embeddings para el contenido de cada chunk."""
    print("🧠 Generando embeddings para cada fragmento...")
    
    contents = [chunk['content'] for chunk in chunks]
    
    # El modelo puede procesar una lista de textos de una sola vez, lo cual es muy eficiente.
    embeddings = model.encode(contents, show_progress_bar=True)
    
    for i, chunk in enumerate(chunks):
        chunk['embedding'] = embeddings[i].tolist() # Convertimos a lista para la inserción
        
    print("   -> Embeddings generados exitosamente.")
    return chunks

def save_to_csv(chunks_with_embeddings: list[dict], output_path: str):
    """Guarda los datos procesados en un archivo CSV."""
    print(f"💾 Guardando datos en el archivo CSV: {output_path}")
    
    if not chunks_with_embeddings:
        print("No hay fragmentos para guardar.")
        return

    # Definimos las cabeceras del CSV
    fieldnames = ['content', 'metadata', 'embedding']

    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        # Escribimos la fila de cabeceras
        writer.writeheader()
        
        # Escribimos cada chunk como una nueva fila
        for chunk in chunks_with_embeddings:
            writer.writerow({
                'content': chunk['content'],
                # Convertimos el diccionario de metadatos a un string JSON
                'metadata': json.dumps(chunk['metadata'], ensure_ascii=False),
                # Convertimos la lista de embedding a un string con el formato que pgvector espera
                'embedding': str(chunk['embedding'])
            })
            
    print(f"✅ ¡Éxito! Se guardaron {len(chunks_with_embeddings)} registros en el archivo CSV.")
    print(f"   Ruta del archivo: {output_path}")


def main():
    """Función principal que orquesta todo el proceso."""
    print("--- Iniciando Aplicación de Procesamiento de Markdown a CSV ---")
    
    # 1. Ocultar la ventana raíz de tkinter
    root = tk.Tk()
    root.withdraw()
    
    # 2. Seleccionar archivo de entrada
    input_file_path = filedialog.askopenfilename(
        title="Selecciona un archivo Markdown (.md) para procesar",
        filetypes=(("Markdown files", "*.md"), ("All files", "*.*"))
    )
    
    if not input_file_path:
        print("No se seleccionó ningún archivo de entrada. Saliendo.")
        return

    # 3. Cargar modelo de IA
    try:
        print(f"⏳ Cargando el modelo de embedding '{MODEL_NAME}'... (Puede tardar la primera vez)")
        model = SentenceTransformer(MODEL_NAME)
        print("   -> Modelo cargado.")
        
        # 4. Procesar el archivo Markdown
        chunks = chunk_markdown(input_file_path)
        if not chunks:
            print("El archivo no contiene texto procesable o está vacío.")
            return
            
        # 5. Generar embeddings
        chunks_with_embeddings = generate_embeddings(chunks, model)
        
        # 6. Pedir al usuario la ubicación para guardar el CSV
        output_file_path = filedialog.asksaveasfilename(
            title="Guardar archivo CSV como...",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*"))
        )
        
        if not output_file_path:
            print("No se seleccionó una ubicación para guardar el archivo. Saliendo.")
            return
            
        # 7. Guardar los datos en el archivo CSV
        save_to_csv(chunks_with_embeddings, output_file_path)

    except Exception as e:
        print(f"❌ Ocurrió un error inesperado: {e}")

    print("--- Proceso finalizado ---")


if __name__ == "__main__":
    main()