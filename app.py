from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Load environment variables from the .env file
load_dotenv()

# Initialize the chat model with low retries so it does not hang
llm = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    max_retries=3,
    timeout=30,
)

# Global token counter for the entire session
tokens = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def get_text(response):
    # Handle responses that come back as a list of content blocks
    if isinstance(response.content, list):
        return "".join(
            part.get("text", "") for part in response.content if isinstance(part, dict)
        )
    return str(response.content)


def count_tokens(response):
    usage = getattr(response, "usage_metadata", None)
    if usage:
        tokens["input_tokens"] += usage.get("input_tokens", 0)
        tokens["output_tokens"] += usage.get("output_tokens", 0)
        details = usage.get("output_token_details") or {}
        tokens["reasoning_tokens"] += details.get("reasoning", 0)


def show_tokens():
    total = tokens["input_tokens"] + tokens["output_tokens"]
    print(
        f"[Tokens acumulados -> Input: {tokens['input_tokens']} | "
        f"Output: {tokens['output_tokens']} | "
        f"Reasoning: {tokens['reasoning_tokens']} | Total: {total}]",
        flush=True,
    )


def detect_route(user_message):
    # Routing: decide whether the student wants a QUIZ or normal CHAT
    router_prompt = (
        "Clasifica el mensaje del estudiante en UNA sola palabra:\n"
        "- QUIZ: si pide preguntas tipo test, un quiz, un cuestionario o ponerse a prueba.\n"
        "- CHAT: si hace una pregunta normal, pide una explicación o quiere conversar.\n"
        "Responde únicamente QUIZ o CHAT, sin puntos ni texto adicional.\n\n"
        f"Mensaje: {user_message}"
    )
    resp = llm.invoke(router_prompt)
    count_tokens(resp)

    if "QUIZ" in get_text(resp).strip().upper():
        return "QUIZ"
    return "CHAT"


def generate_quiz(user_message, history):
    # Grab recent messages in case the student says "make a quiz about this"
    recent_context = "\n".join(
        [msg.content for msg in history[-4:] if not isinstance(msg, SystemMessage)]
    )

    # Prompt Chaining - Step 1: extract 2 key concepts from the topic
    print("Generando conceptos clave...", flush=True)
    concepts_prompt = (
        "Eres un profesor universitario. Basándote en la petición del alumno y el contexto "
        "reciente de la conversación, identifica y explica brevemente 2 conceptos clave del tema.\n\n"
        f"Contexto reciente:\n{recent_context}\n\n"
        f"Petición del alumno: {user_message}"
    )
    concepts_resp = llm.invoke(concepts_prompt)
    count_tokens(concepts_resp)
    concepts = get_text(concepts_resp)

    # Prompt Chaining - Step 2: create 2 multiple-choice questions with answers
    print("Generando preguntas tipo test...", flush=True)
    questions_prompt = (
        "Usando estos 2 conceptos clave, redacta 2 preguntas tipo test (con opciones A, B y C) "
        "y añade al final la solución correcta con una breve explicación:\n\n"
        f"{concepts}"
    )
    questions_resp = llm.invoke(questions_prompt)
    count_tokens(questions_resp)

    return f"Conceptos clave:\n{concepts}\n\nPreguntas tipo test:\n{get_text(questions_resp)}"


def main():
    # List to keep conversation memory across turns
    history = [
        SystemMessage(
            content=(
                "Eres un asistente de estudio de informatica. "
                "Explica los temas de forma clara, sencilla y en español."
            )
        )
    ]

    print("=== Asistente de Estudio (Consola) ===", flush=True)
    print(
        "Puedes hacer preguntas normales o pedir un quiz (ej. 'hazme un quiz sobre SQL').",
        flush=True,
    )
    print("Escribe 'salir' para terminar.", flush=True)

    while True:
        user_message = input("\nTú: ").strip()

        if not user_message:
            continue

        if user_message.lower() in ["salir", "exit", "quit"]:
            print("\nSesión finalizada.", flush=True)
            show_tokens()
            break

        # Store the user's message in memory
        history.append(HumanMessage(content=user_message))

        # Step 1: Routing
        print("Analizando petición...", flush=True)
        route = detect_route(user_message)
        print(f"[Modo detectado: {route}]", flush=True)

        # Step 2: Run the selected workflow
        if route == "QUIZ":
            reply_text = generate_quiz(user_message, history)
        else:
            print("Pensando respuesta...", flush=True)
            chat_resp = llm.invoke(history)
            count_tokens(chat_resp)
            reply_text = get_text(chat_resp)

        # Save the assistant's reply in memory and print it
        history.append(AIMessage(content=reply_text))
        print(f"\nAsistente:\n{reply_text}\n", flush=True)
        show_tokens()


if __name__ == "__main__":
    main()
