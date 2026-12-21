# Ingestão e Busca Semântica com LangChain e Postgres

Solução do desafio "Ingestão e Busca Semântica" do MBA em Engenharia de Software com IA da Full Cycle. O enunciado
original está no [repositório base](https://github.com/devfullcycle/mba-ia-desafio-ingestao-busca).

O projeto lê o `document.pdf`, grava os trechos dele como vetores no PostgreSQL com pgVector e abre um chat no
terminal que responde **só** com base no PDF. O que o documento não cobre recebe a resposta "Não tenho informações
necessárias para responder sua pergunta."

## Como funciona

| Script | O que faz |
|---|---|
| `src/ingest.py` | Carrega o PDF com `PyPDFLoader`, divide em chunks de 1000 caracteres com overlap de 150 (`RecursiveCharacterTextSplitter`), gera os embeddings e grava no pgVector (`PGVector`). |
| `src/search.py` | Vetoriza a pergunta, busca os 10 trechos mais próximos (`similarity_search_with_score(query, k=10)`), monta o prompt do enunciado e chama a LLM. |
| `src/chat.py` | Laço de perguntas e respostas no terminal. Digite `sair` (ou Ctrl+C) para encerrar. |

## Modelos

O provedor é o Google Gemini. Os modelos foram escolhidos na documentação oficial, conferida em 21/12/2026.

| Uso | Modelo | Por quê |
|---|---|---|
| Embeddings | `models/gemini-embedding-001` | Estável e com nível gratuito; gera vetores de 3072 dimensões. |
| Respostas | `gemini-3.5-flash-lite` | O modelo leve da família, com nível gratuito; basta para o volume do desafio. |

O código não define `temperature`: nos modelos Gemini 3.5 o parâmetro está obsoleto, e a documentação do Google manda
omiti-lo. A versão do `langchain-google-genai` fixada no `requirements.txt` ainda envia o padrão dela, 0.7, que o
modelo aceita.

Só o Google foi implementado e testado. Para usar a OpenAI, seria preciso trocar as classes de embeddings e de chat.

## Pré-requisitos

- Python 3.12 (testado com o 3.12.0).
- Docker com Docker Compose.
- Uma chave de API do [Google AI Studio](https://aistudio.google.com/apikey).

## Configuração

Copie o `.env.example` para `.env` e preencha a `GOOGLE_API_KEY`. As outras variáveis já vêm com valores que
funcionam com o `docker-compose.yml` deste repositório.

| Variável | Valor padrão | Para quê |
|---|---|---|
| `GOOGLE_API_KEY` | (vazio) | Chave do Google AI Studio. Fica só no `.env`, que o Git ignora. |
| `GOOGLE_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Modelo de embeddings. |
| `GOOGLE_LLM_MODEL` | `gemini-3.5-flash-lite` | Modelo que escreve as respostas. |
| `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5432/rag` | Conexão com o Postgres do Compose (driver psycopg 3). |
| `PG_VECTOR_COLLECTION_NAME` | `documento_pdf` | Nome da collection no pgVector. |
| `PDF_PATH` | `document.pdf` | PDF a ingerir. Caminho relativo vale a partir da raiz do projeto. |

## Execução

### Linux e macOS

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # e preencha a GOOGLE_API_KEY
docker compose up -d
python src/ingest.py
python src/chat.py
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # e preencha a GOOGLE_API_KEY
docker compose up -d
python src/ingest.py
python src/chat.py
```

Para derrubar o banco, `docker compose down`. Com `docker compose down -v`, o volume com os vetores também é apagado.

## Exemplo

```
Faça sua pergunta (digite 'sair' para encerrar):

PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: R$ 10.000.000,00

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

## Observações

- **Limite do nível gratuito:** os embeddings do Gemini aceitam 30 mil tokens por minuto. O PDF tem 67 chunks, que
  passam disso num lote só. Por isso a ingestão envia lotes de 20 chunks e, quando a API responde 429, espera o tempo
  que ela indica. A ingestão leva de 2 a 3 minutos.
- **Ingestão repetida:** cada execução apaga a collection e grava tudo de novo, sem duplicar trechos. Os embeddings
  são gerados antes de mexer no banco: se a API falhar, os dados anteriores continuam lá. Na primeira execução, o
  `langchain_postgres` mostra "Collection not found"; é só um aviso de que ainda não havia o que apagar.
- **Troca do modelo de embeddings:** como a collection é recriada a cada ingestão, basta mudar o
  `GOOGLE_EMBEDDING_MODEL` e rodar o `ingest.py` de novo.
- **Tipo de embedding:** os trechos do PDF são vetorizados como `RETRIEVAL_DOCUMENT`, e a pergunta, como
  `RETRIEVAL_QUERY`, o par que a documentação do Gemini indica para busca com o `gemini-embedding-001`. O tipo é fixado no código porque o
  `embed_query` da versão do `langchain-google-genai` fixada no `requirements.txt`, sem ele, envia
  `RETRIEVAL_DOCUMENT` também para a pergunta.
- **Mais de uma collection:** o mesmo banco pode ter várias, cada uma com o seu `PG_VECTOR_COLLECTION_NAME`. Os
  trechos recebem ids gerados pela biblioteca, então ingerir o mesmo PDF numa segunda collection não mexe na primeira.
- **Extensão `vector`:** o serviço `bootstrap_vector_ext` do Compose cria a extensão assim que o Postgres fica pronto.
  O `PGVector` também a cria, se faltar, na primeira conexão.
- **Respostas em partes:** o Gemini 3.5 às vezes devolve a resposta dividida em partes, e o `StrOutputParser` da
  versão do LangChain fixada no `requirements.txt` fica só com a primeira (um valor como "R$ 1.080.577.131,56" virava
  "R$ 1"). O `search.py` junta todas as partes de texto antes de responder.
- **Privacidade:** no nível gratuito, o Google pode usar o conteúdo enviado para melhorar os produtos dele. Não use
  dados reais ou confidenciais com essa chave.
- **Testes:** a execução foi testada no Windows 11, com Docker Desktop. Os comandos de Linux e macOS seguem o
  enunciado.
