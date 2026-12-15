# Informe de la Práctica 2.1: Introduction to LLM Applications with LangChain

## 1. Identificación de los miembros del equipo

- **Alumno:** [Nombre Completo]
- **Reparto del trabajo:** Al realizarse de forma individual, todo el trabajo ha sido desarrollado por el mismo integrante, dividido en las siguientes fases:
  1. Configuración del entorno virtual, dependencias (`requirements.txt`) y conexión con la API de Google Gemini mediante `python-dotenv` y `init_chat_model`.
  2. Estudio teórico de los tipos de modelos, técnicas de *prompting* y evaluación de LLMs.
  3. Implementación de los scripts de consola: chatbot con memoria (`chatbot.py`) y los tres patrones de flujo de trabajo (`workflow_patterns_chains.py`, `workflow_patterns_router.py` y `workflow_patterns_parallelization.py`).
  4. Diseño de la aplicación combinada de estudio en consola (`app.py`) y su adaptación a interfaz web con Streamlit (`gui_app.py`).
  5. Medición del consumo de tokens y redacción final de este informe.

---

## 2. Respuestas a las preguntas teóricas

### 2.1. Modelos no razonadores (*non-reasoning*), modelos de razonamiento (*reasoning*) y modelos de decisión

Aunque muchas veces nos referimos a todos los modelos de lenguaje simplemente como "LLMs", en la práctica existen diferencias importantes en cómo generan sus respuestas y para qué problemas convienen más:

- **Modelos no razonadores (*non-reasoning*):**
  - *Concepto:* Son modelos generativos tradicionales que predicen la respuesta directamente en una sola pasada, sin dedicar tokens internos a planificar o comprobar pasos intermedios.
  - *Casos de uso habituales:* Redacción de textos, resúmenes, traducción, extracción de información sencilla, clasificación rápida y chatbots conversacionales donde importa responder rápido.
  - *Implicaciones de diseño:* Tienen baja latencia y un coste de tokens predecible. Sin embargo, para tareas complejas suelen necesitar que el desarrollador divida el problema manualmente en varios pasos (por ejemplo, usando *Prompt Chaining*) o que dé instrucciones muy claras.

- **Modelos de razonamiento (*reasoning*):**
  - *Concepto:* Son modelos entrenados para generar una cadena de pensamiento interna (*reasoning tokens*) antes de dar la respuesta final al usuario. Eso les permite descomponer problemas, probar hipótesis y corregir errores sobre la marcha.
  - *Casos de uso habituales:* Resolución de problemas matemáticos, programación compleja, depuración de código, análisis lógico o planificación de tareas con muchas restricciones.
  - *Implicaciones de diseño:* Mejoran mucho la precisión en problemas difíciles, pero aumentan la latencia y el consumo de tokens (los *reasoning tokens* también cuentan en la factura y en el límite de contexto). Además, suelen requerir *prompts* más centrados en el objetivo final que en decirles paso a paso cómo pensar.

- **Modelos de decisión (*decision models*):**
  - *Concepto:* En lugar de generar texto libre extenso, están orientados a elegir una acción, categoría o ruta concreta a partir de una entrada (como clasificadores, modelos de *routing*, o sistemas de puntuación/selección). En aplicaciones con LLMs, este papel puede hacerlo un modelo pequeño especializado o un LLM rápido con salida restringida.
  - *Casos de uso habituales:* Enrutamiento de peticiones (*routing*), detección de intención del usuario, filtrado de contenido, selección de herramientas o clasificación de tickets.
  - *Implicaciones de diseño:* Deben ser muy rápidos, baratos y deterministas (temperatura baja y salidas estrictas como una sola palabra o un JSON cerrado). Si el modelo de decisión falla, todo el flujo posterior se ejecutará por la rama equivocada.

### 2.2. Técnicas básicas de *prompting* para aplicaciones no agénticas

En aplicaciones donde el flujo de control lo define nuestro código (y no un agente autónomo), la calidad de la aplicación depende en gran medida de cómo redactamos los *prompts*:

1. ***Instruction prompts* (Prompts de instrucciones):**
   - *Qué buscan:* Dar órdenes claras sobre el rol que debe adoptar el modelo, el objetivo de la tarea, el tono y el público al que va dirigido.
   - *Buenas prácticas:* Usar verbos de acción claros ("resume", "clasifica", "enumera"), indicar el contexto necesario y evitar ambigüedades.
2. ***Zero-shot prompting*:**
   - *Qué busca:* Pedir al modelo que realice una tarea directamente sin darle ejemplos previos, confiando en su conocimiento general.
   - *Buenas prácticas:* Funciona muy bien para tareas estándar (traducir, resumir, responder dudas generales). Conviene ser específico con la longitud y el enfoque deseado.
3. ***Few-shot prompting*:**
   - *Qué busca:* Incluir entre 2 y 5 ejemplos de pares entrada-salida dentro del propio *prompt* para enseñar al modelo el estilo, criterio o formato exacto que esperamos.
   - *Buenas prácticas:* Usar ejemplos representativos, variados y coherentes entre sí, cubriendo también casos límite si es posible.
4. ***Format-constrained prompts* (Prompts con restricciones de formato):**
   - *Qué buscan:* Obligar al modelo a responder siguiendo una estructura fija (por ejemplo, una sola palabra como `SOPORTE`, una lista numerada o un objeto JSON) para que el código Python pueda procesar la salida sin romperse.
   - *Buenas prácticas:* Indicar explícitamente qué **no** debe incluir (por ejemplo, "no añadas explicaciones ni signos de puntuación") y, en el código, aplicar siempre una limpieza básica como `.strip().upper()` por seguridad.

### 2.3. Técnicas de evaluación de LLMs (Opcional)

Evaluar una aplicación con LLMs es más difícil que pasar un test unitario tradicional porque una misma pregunta puede tener muchas respuestas válidas. Existen dos grandes enfoques:

- **Evaluación automatizada:**
  - *Cómo funciona:* Usa métricas clásicas (coincidencia exacta, BLEU, ROUGE), comprobaciones de formato (por ejemplo, validar que la salida sea una etiqueta válida) o el enfoque *LLM-as-a-Judge*, donde otro modelo más potente puntúa las respuestas según una rúbrica.
  - *Ventajas:* Rápida, barata, repetible y fácil de integrar cada vez que cambiamos un *prompt*.
  - *Desventajas:* Puede pasar por alto matices, ironía o errores sutiles de veracidad; además, un LLM evaluador puede tener sesgos propios.
  - *Cuándo usarla:* Durante el desarrollo diario, al comparar versiones de *prompts* o cuando hay cientos de casos de prueba.

- **Evaluación humana:**
  - *Cómo funciona:* Personas (desarrolladores, expertos del dominio o usuarios finales) revisan las respuestas y valoran calidad, claridad, tono y precisión.
  - *Ventajas:* Es el criterio más fiable para medir utilidad real, naturalidad y seguridad.
  - *Desventajas:* Lenta, cara y difícil de escalar.
  - *Cuándo usarla:* Antes de lanzar a producción, en tareas creativas o críticas, y para calibrar si nuestras métricas automáticas coinciden con el criterio humano.

---

## 3. Documentación de la implementación

Todos los programas cargan la clave `GOOGLE_API_KEY` desde un archivo `.env` mediante `load_dotenv()` e inicializan el modelo con `init_chat_model("gemini-3.5-flash-lite", model_provider="google_genai", max_retries=1, timeout=30)`.

### 3.1. Ejercicio 3: Chatbot con memoria (`chatbot.py`)
- **Qué hace:** Implementa un chat interactivo por consola mediante un bucle `while True` hasta que el usuario escribe `salir`.
- **Diseño:** Se utiliza una lista simple de Python (`history`) inicializada con un `SystemMessage` que define el comportamiento del asistente. En cada turno se añade un `HumanMessage` con la pregunta, se invoca `llm.invoke(history)` enviando toda la conversación acumulada, y se guarda la contestación como `AIMessage`.
- **Dificultades encontradas:** Al principio es fácil olvidar que el LLM no tiene estado propio; si solo se enviara el último mensaje, no recordaría el nombre del usuario ni preguntas anteriores. Guardar los objetos de mensaje en una lista soluciona esto de forma muy directa, aunque implica que el número de *input tokens* crece en cada turno.

### 3.2. Ejercicio 5: Patrones de flujo de trabajo (*Workflow Patterns*)

1. **Prompt Chaining (`workflow_patterns_chains.py`):**
   - **Qué hace:** Pide al usuario un tema de estudio y ejecuta 3 pasos encadenados: (1) extrae 3 ideas clave, (2) redacta un resumen corto basado en esas ideas y (3) crea una pregunta de repaso con solución a partir del resumen.
   - **Diseño:** Cada llamada al LLM recibe como entrada la salida textual (`resp.content`) del paso anterior. Así se simplifica la tarea en subtareas pequeñas y más controlables.
   - **Dificultades encontradas:** Acumular correctamente los metadatos de tokens en cada llamada sin perder ninguno; para ello se creó la función reutilizable `count_tokens(response)` sobre un diccionario global.

2. **Routing (`workflow_patterns_router.py`):**
   - **Qué hace:** Simula un sistema de atención al cliente. Una primera llamada clasifica la consulta del usuario en `SOPORTE`, `FACTURACION` o `GENERAL`, y un bloque `if/elif/else` envía la consulta a un segundo *prompt* especializado según el departamento.
   - **Diseño:** Separar la clasificación de la generación permite usar instrucciones específicas para cada área sin mezclarlas en un único *prompt* gigante.
   - **Dificultades encontradas:** Conseguir que el modelo clasificador devuelva únicamente una palabra. A veces los LLMs añaden un punto final, espacios o saltos de línea. Para evitar fallos en las comparaciones, se reforzó el *prompt* con restricciones de formato y se normalizó la salida con `.strip().upper()` comprobando la palabra clave.

3. **Parallelization (`workflow_patterns_parallelization.py`):**
   - **Qué hace:** Analiza una idea de negocio lanzando 3 llamadas simultáneas con `concurrent.futures.ThreadPoolExecutor` (ventajas, desventajas y público objetivo) y después realiza una cuarta llamada agregadora que junta los resultados en una conclusión final.
   - **Diseño:** Como los tres primeros análisis son independientes entre sí, ejecutarlos en paralelo reduce notablemente el tiempo de espera total frente a hacerlos de forma secuencial.
   - **Dificultades encontradas:** Evitar condiciones de carrera al actualizar el diccionario global de tokens desde varios hilos a la vez. Se resolvió haciendo que cada hilo devuelva el objeto `response` y llamando a `count_tokens()` en el hilo principal una vez recogidos los resultados con `.result()`.

### 3.3. Ejercicio 6: Aplicación combinada en consola (`app.py`) y en Streamlit (`gui_app.py`)
- **Qué hace:** Es un asistente de estudio con memoria conversacional y contador global de tokens de toda la sesión. Combina **Routing** (detecta si el usuario quiere una conversación normal `CHAT` o un cuestionario `QUIZ`) con **Prompt Chaining** (cuando la ruta es `QUIZ`, primero genera 2 conceptos clave del tema y después redacta 2 preguntas tipo test con sus respuestas).
- **Diseño:**
  - En `app.py`, la memoria vive en una lista local dentro de `main()` y los tokens en un diccionario global, mostrando el acumulado tras cada turno.
  - En `gui_app.py`, se traslada exactamente la misma lógica a una interfaz web con `st.chat_message` y `st.chat_input`. Tanto el historial como el diccionario de tokens se guardan en `st.session_state`, y el consumo acumulado se muestra en la barra lateral (`st.sidebar`) usando `st.metric`, junto con un botón para reiniciar la sesión.
- **Dificultades encontradas:** En Streamlit el script entero se vuelve a ejecutar cada vez que el usuario envía un mensaje. Si se usaran variables normales de Python, el historial y los tokens se reiniciarían a cero en cada interacción. Usar `st.session_state` fue clave para conservar ambos datos. También se pasó un extracto de los últimos mensajes al generador de *quiz* para que funcionara cuando el alumno escribe frases como *"hazme un quiz sobre esto"*.

---

## 4. Discusión sobre el uso de tokens

### 4.1. Cómo funciona el conteo con `usage_metadata`
En LangChain, cada respuesta devuelta por `llm.invoke()` es un objeto `AIMessage` que incluye el atributo `usage_metadata`. Este diccionario contiene, entre otros campos:
- `input_tokens`: número de tokens enviados en el *prompt* (y en el historial si hay memoria).
- `output_tokens`: número de tokens generados por el modelo en su respuesta.
- `output_token_details.get("reasoning", 0)`: si el modelo realiza razonamiento interno, aquí se reflejan los tokens dedicados a pensar antes de responder.

En los ejercicios 5 y 6 se ha centralizado la lectura de estos campos en una función `count_tokens(response)` que suma los valores de cada llamada al diccionario `tokens`, comprobando antes que `usage_metadata` y `output_token_details` existan para evitar errores de tipo `NoneType`.

### 4.2. Comparación de consumo entre patrones

| Patrón / Aplicación | Nº de llamadas al LLM por ejecución | Nivel de consumo de tokens | Motivo principal |
| :--- | :---: | :---: | :--- |
| **Routing** (`workflow_patterns_router.py`) | 2 | Bajo | La primera llamada solo devuelve 1 palabra (`output_tokens` mínimo) y la segunda genera la respuesta final. |
| **Prompt Chaining** (`workflow_patterns_chains.py`) | 3 | Medio | Cada paso reenvía el texto generado en el paso anterior como parte del nuevo *prompt*, por lo que los *input tokens* van acumulándose. |
| **Parallelization** (`workflow_patterns_parallelization.py`) | 4 | Alto | Lanza 3 llamadas completas en paralelo y una cuarta llamada agregadora que recibe como entrada las 3 respuestas anteriores juntas. |
| **App combinada** (`app.py` / `gui_app.py`) | 2 en `CHAT` / 3 en `QUIZ` por turno | Creciente | Al mantener memoria conversacional, cada nuevo turno en modo `CHAT` reenvía todo el historial acumulado, haciendo que los *input tokens* crezcan progresivamente. Además, pedir un `QUIZ` ejecuta 1 llamada de *routing* + 2 de *chaining*. |

En resumen, los patrones con más pasos intermedios o con agregación de múltiples respuestas (**Parallelization** y **Prompt Chaining**) consumen más tokens que un **Routing** simple, aunque permiten obtener resultados más estructurados y fiables. En aplicaciones con memoria, controlar la longitud del historial es importante para que el consumo no se dispare en sesiones largas.

### 4.3. Evidencias de ejecución y consumo real

[Pegar aquí captura o salida real de consola]

---

## 5. Referencias

- **Documentación oficial de LangChain (Python):** [https://python.langchain.com/docs/introduction/](https://python.langchain.com/docs/introduction/)
- **Integración de LangChain con Google Gemini (`langchain-google-genai`):** [https://python.langchain.com/docs/integrations/chat/google_generative_ai/](https://python.langchain.com/docs/integrations/chat/google_generative_ai/)
- **Documentación de Google Gemini API:** [https://ai.google.dev/gemini-api/docs](https://ai.google.dev/gemini-api/docs)
- **Documentación oficial de Streamlit:** [https://docs.streamlit.io/](https://docs.streamlit.io/)
- **Philipp Schmid — *Agentic Patterns*:** [https://www.philschmid.de/agentic-pattern](https://www.philschmid.de/agentic-pattern)
