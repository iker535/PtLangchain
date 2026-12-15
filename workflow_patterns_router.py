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

# Dictionary to track token usage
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
    print("\n--- Resumen de tokens usados ---", flush=True)
    print(f"Input tokens:     {tokens['input_tokens']}", flush=True)
    print(f"Output tokens:    {tokens['output_tokens']}", flush=True)
    print(f"Reasoning tokens: {tokens['reasoning_tokens']}", flush=True)
    print(f"Total tokens:     {total}", flush=True)


def classify_query(query):
    # Ask the model to return only one of the three labels
    router_prompt = (
        "Clasifica la siguiente consulta de un cliente en exactamente UNA palabra: "
        "SOPORTE (problemas técnicos, errores o fallos), "
        "FACTURACION (pagos, cobros, facturas o devoluciones) o "
        "GENERAL (cualquier otra duda o información general).\n"
        "No añadas puntos, explicaciones ni texto extra. Solo la palabra.\n\n"
        f"Consulta: {query}"
    )
    resp = llm.invoke(router_prompt)
    count_tokens(resp)

    # Clean whitespace and convert to uppercase to avoid matching issues
    category = get_text(resp).strip().upper()
    if "SOPORTE" in category:
        return "SOPORTE"
    elif "FACTURACION" in category or "FACTURACIÓN" in category:
        return "FACTURACION"
    else:
        return "GENERAL"


def main():
    print("=== Patrón Routing: Atención al cliente ===", flush=True)
    query = input("Escribe tu consulta: ").strip()

    if not query:
        print("No has escrito ninguna consulta.", flush=True)
        return

    # Step 1: Route the user's query
    print("\nClasificando consulta...", flush=True)
    route = classify_query(query)
    print(f"\n[Ruta elegida]: {route}", flush=True)

    # Step 2: Answer using the selected department role
    print("Generando respuesta...", flush=True)
    if route == "SOPORTE":
        answer_prompt = (
            "Eres un técnico de soporte informático. Da pasos claros y sencillos "
            f"para ayudar al usuario con este problema:\n\n{query}"
        )
    elif route == "FACTURACION":
        answer_prompt = (
            "Eres un agente del departamento de facturación. Responde de forma educada "
            f"y explica qué datos necesitas para revisar su caso:\n\n{query}"
        )
    else:
        answer_prompt = (
            "Eres un agente de atención al cliente general. Responde de forma amable "
            f"y directa a la siguiente duda:\n\n{query}"
        )

    final_resp = llm.invoke(answer_prompt)
    count_tokens(final_resp)

    print("\n[Respuesta]:", flush=True)
    print(get_text(final_resp), flush=True)

    show_tokens()


if __name__ == "__main__":
    main()
