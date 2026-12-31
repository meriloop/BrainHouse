![Dos estudios y una sala de reuniones en las montañas al anochecer](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">Prototipo de investigación en Python para agentes de IA con memorias SQLite independientes y decisiones compartidas.</p>
<p align="center">
  <a href="https://github.com/meriloop/BrainHouse/actions/workflows/check.yml"><img src="https://github.com/meriloop/BrainHouse/actions/workflows/check.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/meriloop/BrainHouse/releases/latest"><img src="https://img.shields.io/github/v/release/meriloop/BrainHouse?color=e7a450" alt="GitHub release"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-16665b" alt="Python 3.11+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/core-standard%20library-525574" alt="Biblioteca estándar"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-253a3b" alt="MIT license"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>Español</strong> · <a href="README.zh-CN.md">简体中文</a></p>

**BrainHouse te ayuda a localizar el error de un equipo de agentes de IA.** Cada agente tiene su propia memoria SQLite. Puedes comprobar qué datos recuperó, comparar su primera respuesta con la revisión y seguir el debate hasta la decisión final.

![Studio muestra la memoria y la decisión de invitar a 12 personas](docs/studio.gif)

[Ver la demo de 36 segundos](https://cdn.jsdelivr.net/gh/meriloop/BrainHouse@v0.2.0/docs/studio.mp4) · [Guía completa](docs/guide.es.md) · [Studio](docs/studio.md) · [MCP](docs/mcp.md)

## Cómo leer la pantalla

Soporte puede atender a **12** personas y los servidores admiten **25**. Hay que respetar ambos límites. La animación muestra cómo las reglas locales aciertan con **12**. Esta captura muestra el mismo problema en una sesión grabada con un modelo local.

![Soporte recuperó el límite de 12 y luego propuso 14. La decisión final superó el límite en dos personas.](docs/recorded-decision.png)

| Dónde mirar | Qué ocurrió |
| --- | --- |
| **Memory**, a la izquierda | Cada círculo representa un registro del agente seleccionado. **#1 Capacity** muestra el plan de personal y su límite de **12**. El borde dorado marca los registros recuperados. Las líneas indican similitud textual y las discontinuas señalan coincidencias más débiles. |
| **Council**, a la derecha | Soporte empezó en **12**. Al evaluar la otra propuesta en el **paso 6**, superó por primera vez su límite. Su revisión fue **14**. Servidores pasó de **20** a **17**. |
| **Decision** | El árbitro eligió **14**. Las propuestas se acercaron, pero dos personas se habrían quedado sin atención. No se enviaron invitaciones. |

El gráfico confirma que se recuperó el dato. No explica por qué cambió la respuesta. Podemos investigar la revisión. En esa sesión el árbitro solo recibió las propuestas revisadas. [Hoy también recibe los límites medidos.](docs/experiment.md)

## Prueba sin conexión

Desde la raíz del repositorio, ejecuta el siguiente comando con Python 3.11 o posterior. La demo utiliza la biblioteca estándar y no requiere claves ni descargar modelos.

```sh
python -m brainhouse.studio
```

Abre [Studio](http://127.0.0.1:8765) y pulsa **Run council**. Selecciona un nodo del grafo para consultar su fuente. Cambia el límite de Support y repite la prueba.

| Límite de soporte | Límite de servidores | Decisión con reglas |
| ---: | ---: | ---: |
| 12 | 25 | 12 invitaciones |
| 40 | 25 | 25 invitaciones |

Pulsa **Play example** y luego **First excess** para examinar el paso 6. En **Measured limits**, elige **Support 12** para comparar la respuesta con la fuente. **Export JSON** guarda la cronología y **Open JSON** la reproduce sin llamar al modelo.

Studio usa bases de datos temporales y un escenario fijo. Para otras tareas, usa la API de Python con un directorio persistente y tus propias funciones de respuesta.

## Conectar un cliente MCP

Instala desde `main` con Python 3.11 o posterior. El paquete 0.2.0 aún no incluye MCP. En Windows usa `.venv/Scripts/python.exe` en lugar de `.venv/bin/python`.

```sh
git clone https://github.com/meriloop/BrainHouse.git
cd BrainHouse
python -m venv .venv
.venv/bin/python -m pip install ".[mcp]"
```

Añade esta entrada a la configuración MCP de un cliente compatible con servidores locales **stdio**. Sustituye las dos rutas por rutas absolutas y guarda los datos en una carpeta privada fuera del repositorio.

```json
{
  "mcpServers": {
    "brainhouse": {
      "command": "/example/BrainHouse/.venv/bin/python",
      "args": ["-m", "brainhouse.mcp_server", "--root", "/example/brainhouse-data", "--agent", "planner"]
    }
  }
}
```

Reinicia el cliente y pide ejecutar `run_pilot` con `support=12` y `servers=25`. La demo usa memoria temporal y devuelve **Invite 12 users.** Usa `recall` para buscar datos persistentes del agente. Añade `--allow-write` a `args` para habilitar `remember`. [Ejemplos y privacidad](docs/mcp.md)

## Usar la biblioteca de Python

Instala el paquete desde el repositorio con `python -m pip install .`.

```python
from brainhouse import Agent, House

house = House("data")
with Agent(house.apartment("support")) as agent:
    agent.learn("Pilot capacity: 12")

with Agent(house.apartment("support")) as agent:
    hits = agent.recall("Pilot capacity", reinforce=False)
    print(hits[0]["text"])  # Pilot capacity: 12
```

Usa el mismo directorio e identificador para recuperar la memoria. Las consultas normales se limitan a los archivos de cada agente. El código con acceso al disco puede leer otros archivos. Usa datos ficticios y revisa las propuestas antes de compartirlas.

## ¿Qué aporta el consejo?

En la [comparación sin conexión](docs/experiment.md), tanto el planificador individual como el consejo de dos agentes resolvieron los ocho casos. El consejo necesitó siete llamadas por caso frente a una del planificador. El experimento permite estudiar ese coste y el efecto de la falta de datos.

[Instalación y conexión de modelos](docs/guide.es.md) · [Memoria y búsqueda](docs/storage.md) · [API del consejo](docs/council.md) · [Contribuir](CONTRIBUTING.md) · [MIT](LICENSE)
