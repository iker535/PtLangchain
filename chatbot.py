from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Load environment variables from the .env file
load_dotenv()

# Initialize the Google Gemini chat model with low retries so it does not hang
llm = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    max_retries=1,
    timeout=30,
)


def get_text(response):
    # Handle responses that come back as a list of content blocks
    if isinstance(response.content, list):
        return "".join(
            part.get("text", "") for part in response.content if isinstance(part, dict)
        )
    return str(response.content)


def main():
    # Simple list to store the full conversation history
    history = [
        SystemMessage(
            content="Eres un asistente virtual amable y claro. Responde siempre en español de forma concisa."
        )
    ]

    print("=== Chatbot por consola (escribe 'salir' para terminar) ===", flush=True)

    while True:
        user_input = input("\nTú: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ["salir", "exit", "quit"]:
            print("¡Hasta luego!", flush=True)
            break

        # Append the user's message to the history
        history.append(HumanMessage(content=user_input))

        print("Pensando...", flush=True)

        # Send the full history so the model remembers previous turns
        response = llm.invoke(history)
        reply_text = get_text(response)

        # Save the model's reply and print it
        history.append(AIMessage(content=reply_text))
        print(f"\nAsistente: {reply_text}", flush=True)


if __name__ == "__main__":
    main()
