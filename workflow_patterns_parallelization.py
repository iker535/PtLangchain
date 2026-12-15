from concurrent.futures import ThreadPoolExecutor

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


def analyze_pros(idea):
    prompt = (
        f"Enumera 3 ventajas principales de esta idea de negocio de forma breve:\n{idea}"
    )
    return llm.invoke(prompt)


def analyze_cons(idea):
    prompt = (
        f"Enumera 3 riesgos o desventajas principales de esta idea de negocio de forma breve:\n{idea}"
    )
    return llm.invoke(prompt)


def analyze_audience(idea):
    prompt = (
        f"Describe brevemente cuál sería el público objetivo ideal para esta idea de negocio:\n{idea}"
    )
    return llm.invoke(prompt)


def main():
    print("=== Patrón Parallelization: Análisis de idea de negocio ===", flush=True)
    idea = input("Describe tu idea de negocio: ").strip()

    if not idea:
        print("No has escrito ninguna idea.", flush=True)
        return

    print("\nLanzando los 3 análisis en paralelo...", flush=True)

    # Run the 3 LLM calls concurrently using threads
    with ThreadPoolExecutor(max_workers=3) as executor:
        pros_future = executor.submit(analyze_pros, idea)
        cons_future = executor.submit(analyze_cons, idea)
        audience_future = executor.submit(analyze_audience, idea)

        pros_resp = pros_future.result()
        cons_resp = cons_future.result()
        audience_resp = audience_future.result()

    # Count tokens on the main thread to avoid concurrency issues
    count_tokens(pros_resp)
    count_tokens(cons_resp)
    count_tokens(audience_resp)

    pros_text = get_text(pros_resp)
    cons_text = get_text(cons_resp)
    audience_text = get_text(audience_resp)

    print("\n[1. Ventajas]", flush=True)
    print(pros_text, flush=True)

    print("\n[2. Desventajas / Riesgos]", flush=True)
    print(cons_text, flush=True)

    print("\n[3. Público objetivo]", flush=True)
    print(audience_text, flush=True)

    # Final aggregator call combining all three analyses
    print("\nGenerando conclusión final...", flush=True)
    conclusion_prompt = (
        f"Idea de negocio: {idea}\n\n"
        f"Ventajas:\n{pros_text}\n\n"
        f"Desventajas:\n{cons_text}\n\n"
        f"Público objetivo:\n{audience_text}\n\n"
        "Redacta una conclusión final corta valorando si la idea es viable y dando un consejo práctico."
    )
    final_resp = llm.invoke(conclusion_prompt)
    count_tokens(final_resp)

    print("\n[Conclusión final]", flush=True)
    print(get_text(final_resp), flush=True)

    show_tokens()


if __name__ == "__main__":
    main()
