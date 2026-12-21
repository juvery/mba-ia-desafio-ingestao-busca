"""Chat no terminal: cada pergunta é respondida só com base no PDF ingerido."""
from search import search_prompt

COMANDOS_SAIR = {"sair", "exit", "quit"}


def main():
    chain = search_prompt()

    if not chain:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return

    print("Faça sua pergunta (digite 'sair' para encerrar):\n")
    while True:
        try:
            pergunta = input("PERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not pergunta:
            continue
        if pergunta.lower() in COMANDOS_SAIR:
            break
        try:
            resposta = chain(pergunta)
        except Exception as erro:
            resposta = f"Erro ao consultar: {erro}"
        print(f"RESPOSTA: {resposta}\n")


if __name__ == "__main__":
    main()
