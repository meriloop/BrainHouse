![Dos estudios y una sala de reuniones en las montañas al anochecer](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">Cada agente tiene su propia memoria en SQLite. Cuando toca decidir, los agentes deliberan juntos.</p>
<p align="center"><samp>0.2.0 &nbsp; / &nbsp; Python 3.11+ &nbsp; / &nbsp; biblioteca estándar &nbsp; / &nbsp; MIT</samp></p>

<p align="center"><a href="README.md">English</a> · <strong>Español</strong> · <a href="README.zh-CN.md">简体中文</a></p>

## Para qué sirve BrainHouse

BrainHouse es una biblioteca de Python para estudiar cómo toman decisiones varios agentes con memorias independientes. Studio permite seguir un ejemplo desde el dato recuperado hasta la respuesta final. La API de Python permite definir tareas, conectar modelos y conservar la memoria entre sesiones.

**¿Cuántas personas pueden participar en una prueba piloto?** Soporte puede atender a 12 y los servidores admiten 25. La decisión debe respetar ambos límites. Cambia un dato, repite el consejo y comprueba qué fuente determina el nuevo resultado.

[Vídeo de 36 segundos](docs/studio.mp4) · [Guía en inglés](docs/studio.md)

[Inicio rápido](#inicio-rápido) · [Conectar un modelo local con Basalt](#conectar-un-modelo-local-con-basalt) · [Proveedor en la nube opcional](#proveedor-en-la-nube-opcional) · [Búsqueda semántica local](#búsqueda-semántica-local) · [Memoria local](#memoria-local) · [Solución de problemas](#solución-de-problemas)

## Inicio rápido

Instala Python 3.11 o posterior. Tras clonar el repositorio o descomprimir el código fuente, abre una terminal en la carpeta que contiene `pyproject.toml`. La demo sin conexión usa la biblioteca estándar y no requiere claves ni instalación de paquetes. Si tu sistema usa `python3` o `py`, sustituye `python` en los ejemplos.

```sh
python --version
python -m brainhouse.studio
```

Abre [BrainHouse Studio](http://127.0.0.1:8765) y pulsa **Run council**. Sigue las propuestas, las críticas y las revisiones junto al grafo de memoria. Cambia de agente, inspecciona una fuente y selecciona el nodo de la decisión para ver los registros recuperados. Sube el límite de Support de 12 a 40 y repite la prueba. El resultado pasa de 12 a 25.

Por defecto, la demo usa reglas locales y bases de datos SQLite temporales. Guarda la sesión con **Export JSON** y ábrela con **Open JSON**. La reproducción no llama a ningún modelo. La [configuración del servidor](docs/studio.md#optional-model-mode) permite conectar servidores locales compatibles como Basalt o activar explícitamente un proveedor en la nube.

Pulsa **Play example** para ver cómo un modelo local recomendó 14 invitaciones con un límite de 12. La reproducción no requiere un modelo ni un archivo aparte.

**Stop** interrumpe la ronda. El proveedor podría terminar una petición en curso. Pulsa **Ctrl+C** en la terminal para cerrar Studio.

## Instalación de la biblioteca

Para importar BrainHouse desde otro proyecto, crea y activa un entorno virtual. Elige los comandos de tu sistema.

**Windows · PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux · Bash**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Desde el código fuente ejecuta `python -m pip install .`. La compilación puede descargar herramientas. Para instalar sin conexión, usa en su lugar el siguiente comando en la carpeta que contiene el archivo wheel.

```sh
python -m pip install --no-index ./meriloop_brainhouse-0.2.0-py3-none-any.whl
```

## Conectar un modelo local con Basalt

Inicia Basalt por separado y carga un modelo. El servidor debe aceptar peticiones de chat compatibles con OpenAI en `/v1/chat/completions` mediante HTTP en `127.0.0.1`, sin autenticación. Anota el **puerto** y el **identificador exacto del modelo**. Deja el servidor activo. Abre otra terminal, activa el entorno y elige uno de los bloques siguientes.

**PowerShell 7**

```powershell
pwsh -NoProfile -Command {
    $port = Read-Host "Local model server port"
    $env:BRAINHOUSE_ORIGIN = "http://127.0.0.1:$port"
    $env:BRAINHOUSE_MODEL = Read-Host "Local model ID"
    python -m brainhouse.studio --mode local --port 0
}
```

**Bash**

```bash
(
    read -r -p "Local model server port: " port
    read -r -p "Local model ID: " model
    BRAINHOUSE_ORIGIN="http://127.0.0.1:$port" BRAINHOUSE_MODEL="$model" \
        python -m brainhouse.studio --mode local --port 0
)
```

Introduce solo el número de puerto cuando se solicite. Studio elige otro puerto libre para el navegador. Abre la dirección que aparece junto a **BrainHouse Studio (local)** y pulsa **Run council**. Una ronda completa envía siete peticiones al mismo modelo. Cada respuesta debe contener un objeto JSON como `{"count":12}`, con un entero de 0 a 999. Studio redacta las frases que acompañan las cifras. La reproducción no llama al modelo.

## Proveedor en la nube opcional

Configura `BRAINHOUSE_ORIGIN` con el origen HTTPS del proveedor sin ruta ni parámetros y `BRAINHOUSE_MODEL` con el identificador del modelo. Si hace falta, proporciona `BRAINHOUSE_API_KEY` al proceso mediante un gestor de secretos. No incluyas claves en archivos, comandos, URL ni en el navegador. Ejecuta `python -m brainhouse.studio --mode cloud --port 0`. Cada ejecución confirmada envía datos sintéticos y cifras públicas al proveedor y puede generar cargos. [Configuración](docs/studio.md#optional-model-mode).

## Búsqueda semántica local

El modelo de chat genera respuestas. Un modelo independiente permite buscar por significado. Studio conserva la búsqueda léxica para reproducir las sesiones. Para probar la búsqueda semántica con la API o la prueba de recuperación, instala las dependencias opcionales desde el código fuente. Usa una carpeta local de confianza de Sentence Transformers con `modules.json` y pesos safetensors.

```sh
python -m pip install ".[semantic]"
```

**PowerShell**

```powershell
$env:BRAINHOUSE_ENCODER_DIR = Read-Host "Local encoder directory"
```

**Bash**

```bash
read -r -p "Local encoder directory: " BRAINHOUSE_ENCODER_DIR
export BRAINHOUSE_ENCODER_DIR
```

Asigna la ruta a `BRAINHOUSE_ENCODER_DIR` en la terminal actual. Ejecuta `python -m brainhouse.retrieval_probe` y compara `baseline` con `candidate`. Comprueba si se activó la búsqueda léxica de respaldo. El modelo se carga en la CPU desde archivos locales. [Ejemplo en Python](docs/storage.md#optional-semantic-search).

## Prueba sin conexión

Alicia sabe cuándo se lanza Kestrel. Bob conoce la fecha de Merlin. ¿Puede uno recuperar la fecha que guardó el otro?

Ejecuta la demo desde la raíz del repositorio con Python 3.11 o posterior. Las bases de datos son temporales. No hace falta una clave de API.

```sh
python -m brainhouse
```

```text
After reopening both databases
Query      Alice   Bob
Kestrel    hit     -
Merlin     -       hit

Council / scripted responses
alice: Limit Tuesday to a pilot.
bob: Keep the full release on Friday.
decision: Pilot Tuesday. Full release Friday.
```

La primera parte escribe en dos archivos SQLite, los cierra y repite las consultas al abrirlos de nuevo. La segunda usa respuestas predefinidas para mostrar cómo circula la información. [Ver la demo](brainhouse/__main__.py).

## Memoria local

Para usar la biblioteca en otro proyecto, ejecuta `python -m pip install .` desde la raíz del repositorio. Para recuperar la memoria utiliza el mismo directorio y el mismo identificador de agente.

El ejemplo guarda los datos en `data/apartments/alice/brain.db`. Mantén ese directorio fuera de Git. Usa `reinforce=False` para consultar sin aumentar el peso de los recuerdos.

```python
from brainhouse import Agent, House

house = House("data")
with Agent(house.apartment("alice")) as alice:
    alice.learn("Kestrel launches on Tuesday.")

with Agent(house.apartment("alice")) as alice:
    print(alice.recall("Kestrel", reinforce=False)[0]["text"])
    # Kestrel launches on Tuesday.
```

## Decisiones en grupo

Para tu propia tarea, sustituye las dos instancias de `Reviewer()` del ejemplo siguiente por funciones `respond(stage, prompt)` y pasa una función `arbitrate(stage, prompt)` a `run_council`. Ambas devuelven texto. Si el modelo conserva el historial, usa una sesión independiente para cada agente.

| Etapa | Información que recibe cada participante |
| --- | --- |
| Propuesta | La tarea, sus propios recuerdos pertinentes y los resultados de sus herramientas. |
| Crítica | Cada agente revisa las propuestas de los demás. |
| Revisión | El autor recibe su propuesta y los comentarios sobre ella. |
| Síntesis | El árbitro recibe la tarea y las versiones finales. Cada agente guarda el episodio en su base de datos. |

Una ronda con tres agentes requiere **13 llamadas** a las funciones de respuesta. [Interfaz y ejemplo en inglés](docs/council.md).

## Cambia un dato y observa la decisión

¿Cuántos usuarios pueden participar en una prueba piloto? Soporte e infraestructura guardan sus límites por separado. Cada agente propone una cifra y la revisa al conocer el límite del otro equipo.

```sh
python -m brainhouse.pilot
```

```text
Support 12 / Servers 25 -> Invite 12 users.
Support 40 / Servers 25 -> Invite 25 users.
```

El [ejemplo](brainhouse/pilot.py) usa reglas de Python sin llamar a un modelo. Cambia cualquiera de las cifras para ver qué equipo limita el tamaño del piloto.

### ¿Sigue vigente la decisión de ayer?

Después de la votación, el equipo de soporte reduce su límite de 12 a 3
personas. Vuelve a abrir las dos bases y usa el identificador de la ronda
para comprobar las copias. El ejemplo funciona sin conexión y elimina los
archivos temporales al terminar.

```python
from tempfile import TemporaryDirectory
from uuid import uuid4
from brainhouse import Agent, House, inspect_round, run_council
from brainhouse.pilot import Reviewer, decide

with TemporaryDirectory() as root:
    house = House(root)
    key = uuid4()
    with (
        Agent(house.apartment("support"), respond=Reviewer()) as support,
        Agent(house.apartment("servers"), respond=Reviewer()) as servers,
    ):
        limit = support.learn("Pilot capacity: 12")
        servers.learn("Pilot capacity: 25")
        vote = run_council(
            "Pilot capacity", [support, servers], arbitrate=decide,
            round_id=key, require_current_sources=True,
        )
        print(vote["synthesis"])  # Invite 12 users.
        support.correct_fact(limit, "Pilot capacity: 3")

    with Agent(house.apartment("support")) as a, Agent(house.apartment("servers")) as b:
        report = inspect_round(key, [a, b], include_retrieval=True)
        assert report["same_synthesis"]
        for name, copy in report["participants"].items():
            assert copy["source_count"] == 1
            assert copy["proposal_backend"] == "lexical"
            assert copy["proposal_reinforced"] is True
            print(name, copy["status"])
```

Ambos agentes guardaron la misma decisión. Soporte muestra `outdated`
porque cambió su límite. Infraestructura muestra `current` porque sus
propios datos siguen vigentes. Convoca otro consejo antes de enviar las
invitaciones.

Si una fuente cambia durante la ronda, la [verificación de fuentes](docs/council.md#changes-during-a-discussion)
puede detenerla con la excepción `StaleProposal`. Cada base guarda la
decisión por separado. [Revisa las copias](docs/council.md#check-the-copies-before-reusing-a-decision)
antes de volver a intentarlo.

## Mide los resultados

Ejecuta los comandos de esta sección desde el código fuente para acceder a la grabación y las guías.

```sh
python -m brainhouse.experiment
python -m brainhouse.experiment --studio-depth
python -m brainhouse.experiment --changing-limits
python -m brainhouse.experiment --round-lookup
python -m brainhouse.retrieval_probe
python -m brainhouse.retrieval_probe --history
python -m brainhouse.retrieval_probe --history --words
```

Desde la raíz del proyecto, sigue el cambio de 12 a 14 invitaciones y consulta el [plan para comparar las recomendaciones](docs/experiment.md#change-only-the-recommended-number). Ambos comandos funcionan sin conexión. El segundo prepara ocho solicitudes sin enviarlas.

```sh
python -m brainhouse.experiment --compare-arbiters docs/pilot-over-capacity.json
python -m brainhouse.experiment --compare-reviews docs/pilot-over-capacity.json --vary-review
```

Usa [`--round-lookup`](docs/experiment.md#asking-about-a-specific-past-round) para comprobar si la respuesta procede de la ronda solicitada. El [ejemplo en Python](docs/council.md#read-a-decision-for-a-known-round) muestra cómo conservar el acceso a la decisión original al corregir un dato.

Para consultar decisiones anteriores, usa `agent.recall(query, kinds=("episode",), reinforce=False)`. Omite `kinds` si también necesitas datos actuales. Compara las dos [búsquedas en el historial](docs/storage.md#retrieving-both-sources) con los comandos anteriores. `--words` usa la frecuencia de las palabras e ignora su orden.

Compara `accuracy` con `joint_accuracy`. La segunda métrica exige un resultado correcto y que los agentes hayan recibido los dos límites vigentes. La [prueba de profundidad](docs/experiment.md#studio-retrieval-depth) muestra cuántos registros necesita leer cada agente en Studio.

En el [experimento con reglas](docs/experiment.md), las cuatro condiciones acertaron los ocho casos. El consejo hizo siete veces más llamadas a las funciones de respuesta que un solo agente. La [prueba de recuperación](docs/storage.md#reproduce-the-retrieval-probe) muestra los fallos de la búsqueda léxica. Para evaluar la búsqueda semántica, instala el extra `semantic` y proporciona un codificador local.

## Solución de problemas

- **No module named brainhouse** — vuelve al directorio de `pyproject.toml` o instala el wheel con el mismo intérprete.
- **Puerto ocupado** — ejecuta `python -m brainhouse.studio --port 0` y abre la dirección indicada.
- **Model error** — comprueba el servidor, el ID y el formato JSON. El origen debe omitir `/v1`. Reinicia Studio tras cambiar la configuración.

## Límites

BrainHouse es una biblioteca experimental para aplicaciones pequeñas de Python en entornos de confianza. Cada consulta recorre la base local y compara palabras y pares de palabras mediante una función hash. Puede omitir paráfrasis o devolver coincidencias irrelevantes.

**Compatibilidad de datos.** La versión 0.2.0 abre directamente las bases de la versión 0.1.0. Usa un directorio nuevo para los prototipos anteriores con otro formato de vectores.

Cada agente consulta su propio archivo. El código con acceso al sistema de archivos podría leer otras bases y el modelo podría incluir información local en una propuesta compartida. Usa datos ficticios para las pruebas.

[Almacenamiento](docs/storage.md) · [Guía de desarrollo](CONTRIBUTING.md) · [Licencia MIT](LICENSE)
