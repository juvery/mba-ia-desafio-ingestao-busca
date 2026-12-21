"""Busca: vetoriza a pergunta, traz os 10 chunks mais próximos do pgVector, monta o prompt e chama a LLM."""
import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

K = 10
VARIAVEIS = ("GOOGLE_API_KEY", "GOOGLE_EMBEDDING_MODEL", "GOOGLE_LLM_MODEL", "DATABASE_URL", "PG_VECTOR_COLLECTION_NAME")

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def texto_da_resposta(mensagem):
    """Junta todas as partes de texto da resposta da LLM.

    Os modelos Gemini 3.5 às vezes devolvem a resposta em várias partes, e o StrOutputParser desta versão do
    LangChain fica só com a primeira: "R$ 1.080.577.131,56" virava "R$ 1". Blocos de raciocínio ficam de fora.
    """
    conteudo = mensagem.content
    if isinstance(conteudo, str):
        return conteudo
    partes = []
    for bloco in conteudo:
        if isinstance(bloco, str):
            partes.append(bloco)
        elif isinstance(bloco, dict) and bloco.get("type", "text") == "text":
            partes.append(bloco.get("text", ""))
    return "".join(partes)


def buscar(store, pergunta):
    """Os K chunks mais próximos da pergunta, com a distância de cada um (menor é mais próximo)."""
    return store.similarity_search_with_score(pergunta, k=K)


def search_prompt(question=None):
    """Prepara a busca e devolve uma função que responde a uma pergunta.

    Com `question`, já devolve a resposta dessa pergunta. Se a configuração falhar, mostra o motivo e
    devolve None, que o chat.py trata como erro de inicialização.
    """
    faltando = [nome for nome in VARIAVEIS if not os.getenv(nome)]
    if faltando:
        print(f"Variáveis ausentes no .env: {', '.join(faltando)}")
        return None

    try:
        # A pergunta é vetorizada como consulta, e os trechos, na ingestão, como documento: é o par que a documentação
        # do Gemini indica para busca. O tipo vai fixado aqui porque o embed_query do langchain-google-genai 2.1.9,
        # sem ele, envia RETRIEVAL_DOCUMENT.
        embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("GOOGLE_EMBEDDING_MODEL"), task_type="RETRIEVAL_QUERY")
        store = PGVector(
            embeddings=embeddings,
            collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
            connection=os.getenv("DATABASE_URL"),
            use_jsonb=True,
        )
        # Nenhuma temperature definida aqui: nos modelos Gemini 3.5 o parâmetro está obsoleto. A versão fixada do
        # langchain-google-genai ainda envia o padrão dela (0.7), que o modelo aceita.
        llm = ChatGoogleGenerativeAI(model=os.getenv("GOOGLE_LLM_MODEL"))
    except Exception as erro:
        print(f"Falha ao preparar a busca: {erro}")
        return None

    chain = PromptTemplate.from_template(PROMPT_TEMPLATE) | llm | RunnableLambda(texto_da_resposta)

    def responder(pergunta):
        resultados = buscar(store, pergunta)
        if not resultados:
            return "O banco não tem nenhum trecho do PDF. Rode antes: python src/ingest.py"
        contexto = "\n\n".join(documento.page_content for documento, _distancia in resultados)
        return chain.invoke({"contexto": contexto, "pergunta": pergunta}).strip()

    if question is not None:
        return responder(question)
    return responder
