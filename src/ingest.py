"""Ingestão do PDF: lê, divide em chunks, gera os embeddings e grava no PostgreSQL com pgVector.

Uso, na raiz do projeto: python src/ingest.py
Pode rodar de novo quando quiser: a collection é recriada do zero, sem duplicar chunks.
"""
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")
RAIZ = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
VARIAVEIS = ("GOOGLE_API_KEY", "GOOGLE_EMBEDDING_MODEL", "DATABASE_URL", "PG_VECTOR_COLLECTION_NAME", "PDF_PATH")
# O nível gratuito do Gemini limita os embeddings a 30 mil tokens por minuto: o PDF inteiro, num lote só,
# passa disso. Lotes menores, e uma espera quando a API responde 429, cabem no limite.
CHUNKS_POR_LOTE = 20
TENTATIVAS = 4
ESPERA_PADRAO_S = 60


def gerar_embeddings(embeddings, textos):
    vetores = []
    for inicio in range(0, len(textos), CHUNKS_POR_LOTE):
        lote = textos[inicio:inicio + CHUNKS_POR_LOTE]
        for tentativa in range(1, TENTATIVAS + 1):
            try:
                vetores.extend(embeddings.embed_documents(lote))
                break
            except Exception as erro:
                mensagem = str(erro)
                if "429" not in mensagem or tentativa == TENTATIVAS:
                    raise
                pedido = re.search(r"retry in ([\d.]+)s", mensagem)
                espera = float(pedido.group(1)) + 1 if pedido else ESPERA_PADRAO_S
                print(f"Limite de requisições da API atingido; nova tentativa em {espera:.0f} s.")
                time.sleep(espera)
        print(f"Embeddings: {len(vetores)} de {len(textos)} chunks.")
    return vetores


def caminho_pdf() -> Path:
    """PDF_PATH relativo vale a partir da raiz do projeto, de onde quer que o script seja chamado."""
    caminho = Path(PDF_PATH)
    return caminho if caminho.is_absolute() else RAIZ / caminho


def ingest_pdf():
    faltando = [nome for nome in VARIAVEIS if not os.getenv(nome)]
    if faltando:
        raise RuntimeError(f"Variáveis ausentes no .env: {', '.join(faltando)}")

    pdf = caminho_pdf()
    if not pdf.is_file():
        raise FileNotFoundError(f"PDF não encontrado: {pdf}")

    paginas = PyPDFLoader(str(pdf)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(paginas)
    if not chunks:
        raise RuntimeError("O PDF não tem texto extraível.")
    print(f"{len(paginas)} páginas, {len(chunks)} chunks de até {CHUNK_SIZE} caracteres (overlap {CHUNK_OVERLAP}).")

    textos = [chunk.page_content for chunk in chunks]
    # Grava só o nome do arquivo, e não o caminho completo da máquina de quem rodou.
    metadados = [{**chunk.metadata, "source": pdf.name} for chunk in chunks]

    # Os trechos são vetorizados como documento; a pergunta, no search.py, como consulta.
    embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("GOOGLE_EMBEDDING_MODEL"), task_type="RETRIEVAL_DOCUMENT")
    # Os vetores são gerados antes de mexer no banco: se a API falhar, a collection anterior continua intacta.
    vetores = gerar_embeddings(embeddings, textos)
    print(f"{len(vetores)} embeddings gerados, com {len(vetores[0])} dimensões.")

    # pre_delete_collection apaga a collection e a recria: a ingestão pode rodar de novo sem duplicar,
    # e a troca do modelo de embeddings não esbarra na dimensão dos vetores antigos.
    store = PGVector(
        embeddings=embeddings,
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True,
        pre_delete_collection=True,
    )
    # Sem ids próprios: a biblioteca gera um UUID por trecho. O id é chave única da tabela inteira, e não de cada
    # collection; ids montados só a partir do PDF fariam uma segunda collection sobrescrever os trechos da primeira.
    store.add_embeddings(texts=textos, embeddings=vetores, metadatas=metadados)
    print(f"Ingestão concluída: {len(vetores)} chunks na collection '{os.getenv('PG_VECTOR_COLLECTION_NAME')}'.")


if __name__ == "__main__":
    try:
        ingest_pdf()
    except Exception as erro:
        print(f"Falha na ingestão: {erro}", file=sys.stderr)
        sys.exit(1)
