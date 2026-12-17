# Introduction to LLM Applications with LangChain

A practical project introducing Large Language Model (LLM) application development using **LangChain**, the **Google Gemini** API, **Streamlit**, and **uv** for dependency and environment management.

## Project Structure

- **`chatbot.py`**: Interactive console chatbot with conversation memory.
- **`workflow_patterns_chains.py`**: *Prompt Chaining* example (chaining sequential LLM calls on a study topic).
- **`workflow_patterns_router.py`**: *Routing* example (classifying customer support queries into `SOPORTE`, `FACTURACION`, or `GENERAL`).
- **`workflow_patterns_parallelization.py`**: *Parallelization* example (running parallel business-idea analyses with `ThreadPoolExecutor` followed by a final synthesis).
- **`app.py`**: Console study assistant combining memory, *Routing* (`CHAT` / `QUIZ`), *Prompt Chaining*, and global token tracking.
- **`gui_app.py`**: Web-based version of the study assistant built with **Streamlit**.
- **`INFORME_PRACTICA.md`**: Theoretical and technical report for the practice.

