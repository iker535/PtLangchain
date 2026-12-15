import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Load environment variables from the .env file
load_dotenv()

# Initialize the Google Gemini chat model with low retries so it does not hang
llm = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai",
    max_retries=3,
    timeout=30,
)

# Basic Streamlit page configuration
st.set_page_config(page_title="Asistente de Estudio")
st.title("Asistente de Estudio con LangChain")
st.caption("Haz preguntas sobre cualquier tema o pide un quiz (ej. 'Hazme un quiz sobre redes').")

# Initialize session state for chat history and accumulated tokens
if "history" not in st.session_state:
    st.session_state.history = [
        SystemMessage(
            content=(
                "Eres un asistente de estudio de informatica . "
                "Explica los temas de forma clara, sencilla y en español."
            )
        )
    ]

if "tokens" not in st.session_state:
    st.session_state.tokens = {
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
    }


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
        st.session_state.tokens["input_tokens"] += usage.get("input_tokens", 0)
        st.session_state.tokens["output_tokens"] += usage.get("output_tokens", 0)
        details = usage.get("output_token_details") or {}
        st.session_state.tokens["reasoning_tokens"] += details.get("reasoning", 0)


def detect_route(user_message):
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
    recent_context = "\n".join(
        [msg.content for msg in history[-4:] if not isinstance(msg, SystemMessage)]
    )

    # Chain step 1: extract 2 key concepts
    concepts_prompt = (
        "Eres un profesor universitario. Basándote en la petición del alumno y el contexto "
        "reciente de la conversación, identifica y explica brevemente 2 conceptos clave del tema.\n\n"
        f"Contexto reciente:\n{recent_context}\n\n"
        f"Petición del alumno: {user_message}"
    )
    concepts_resp = llm.invoke(concepts_prompt)
    count_tokens(concepts_resp)
    concepts = get_text(concepts_resp)

    # Chain step 2: write 2 multiple-choice questions with answers
    questions_prompt = (
        "Usando estos 2 conceptos clave, redacta 2 preguntas tipo test (con opciones A, B y C) "
        "y añade al final la solución correcta con una breve explicación:\n\n"
        f"{concepts}"
    )
    questions_resp = llm.invoke(questions_prompt)
    count_tokens(questions_resp)

    return f"**Conceptos clave:**\n{concepts}\n\n**Preguntas tipo test:**\n{get_text(questions_resp)}"


# Render previous messages (skipping the SystemMessage)
for msg in st.session_state.history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# Chat input box
user_message = st.chat_input("Escribe tu duda o pide un quiz...")

if user_message:
    # Display and store the user's message
    st.session_state.history.append(HumanMessage(content=user_message))
    with st.chat_message("user"):
        st.markdown(user_message)

    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            # Step 1: Routing
            route = detect_route(user_message)

            # Step 2: Normal chat or Quiz chain
            if route == "QUIZ":
                reply_text = generate_quiz(user_message, st.session_state.history)
            else:
                chat_resp = llm.invoke(st.session_state.history)
                count_tokens(chat_resp)
                reply_text = get_text(chat_resp)

            st.caption(f"Ruta usada: {route}")
            st.markdown(reply_text)

    # Save the assistant's reply in history
    st.session_state.history.append(AIMessage(content=reply_text))

# Sidebar showing accumulated token usage
with st.sidebar:
    st.header("Uso de tokens")
    usage_stats = st.session_state.tokens
    total = usage_stats["input_tokens"] + usage_stats["output_tokens"]

    st.metric("Input tokens", usage_stats["input_tokens"])
    st.metric("Output tokens", usage_stats["output_tokens"])
    st.metric("Reasoning tokens", usage_stats["reasoning_tokens"])
    st.metric("Total tokens", total)

    if st.button("Reiniciar conversación"):
        st.session_state.history = [st.session_state.history[0]]
        st.session_state.tokens = {
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
        }
        st.rerun()
