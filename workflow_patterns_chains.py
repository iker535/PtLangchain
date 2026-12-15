from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load environment variables from the .env file
load_dotenv()

# Initialize the chat model with low retries so it does not hang
llm = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    max_retries=1,
    timeout=30,
)

# Global dictionary to accumulate tokens across all calls
tokens = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def get_text(response):
    # Handle responses that come back as a list of content blocks
    if isinstance(response.content, list):
        return "".join(
            part.get("text", "") for part in response.content if isinstance(part, dict)
        )
    return str(response.content)


def count_tokens(response):
    # Extract usage metadata from the response if available
    usage = getattr(response, "usage_metadata", None)
    if usage:
        tokens["input_tokens"] += usage.get("input_tokens", 0)
        tokens["output_tokens"] += usage.get("output_tokens", 0)
        details = usage.get("output_token_details") or {}
        tokens["reasoning_tokens"] += details.get("reasoning", 0)


def show_tokens():
    total = tokens["input_tokens"] + tokens["output_tokens"]
    print("\n--- Resumen de tokens usados ---", flush=True)
    print(f"Input tokens:     {tokens['input_tokens']}", flush=True)
    print(f"Output tokens:    {tokens['output_tokens']}", flush=True)
    print(f"Reasoning tokens: {tokens['reasoning_tokens']}", flush=True)
    print(f"Total tokens:     {total}", flush=True)


def main():
    print("=== Patrón Prompt Chaining: Asistente de repaso ===", flush=True)
    topic = input("Introduce un tema de estudio (ej. Redes TCP/IP): ").strip()

    if not topic:
        print("No has escrito ningún tema.", flush=True)
        return

    # Step 1: Generate 3 key ideas about the topic
    print("\nEjecutando paso 1...", flush=True)
    step1_prompt = (
        f"Actúa como profesor de informática. Dado el tema '{topic}', "
        "enumera exactamente 3 ideas clave muy claras y breves en español."
    )
    resp1 = llm.invoke(step1_prompt)
    count_tokens(resp1)
    key_ideas = get_text(resp1)

    print("\n[Paso 1 - 3 Ideas clave]", flush=True)
    print(key_ideas, flush=True)

    # Step 2: Write a short summary using the ideas from the previous step
    print("\nEjecutando paso 2...", flush=True)
    step2_prompt = (
        "Con las siguientes 3 ideas clave, redacta un resumen corto de un solo párrafo "
        f"fácil de memorizar para un examen:\n\n{key_ideas}"
    )
    resp2 = llm.invoke(step2_prompt)
    count_tokens(resp2)
    summary = get_text(resp2)

    print("\n[Paso 2 - Resumen corto]", flush=True)
    print(summary, flush=True)

    # Step 3: Create a review question based on the summary
    print("\nEjecutando paso 3...", flush=True)
    step3_prompt = (
        "A partir de este resumen, crea 1 pregunta de repaso para comprobar si el alumno "
        f"lo ha entendido e incluye también la respuesta correcta:\n\n{summary}"
    )
    resp3 = llm.invoke(step3_prompt)
    count_tokens(resp3)

    print("\n[Paso 3 - Pregunta de repaso]", flush=True)
    print(get_text(resp3), flush=True)

    # Print total tokens spent across all 3 steps
    show_tokens()


if __name__ == "__main__":
    main()
