![Dos estudios y una sala de reuniones en las montañas al anochecer](docs/house.png)

<h1 align="center">BrainHouse</h1>
<p align="center">Cada agente tiene su propia memoria en SQLite. Cuando toca decidir, los agentes deliberan juntos.</p>
<p align="center"><samp>Python 3.11+ &nbsp; / &nbsp; biblioteca estándar &nbsp; / &nbsp; MIT</samp></p>

<p align="center"><a href="README.md">English</a> · <strong>Español</strong> · <a href="README.zh-CN.md">简体中文</a></p>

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

## Memoria local

Para usar la biblioteca en otro proyecto, ejecuta `python -m pip install .` desde la raíz del repositorio. Para recuperar la memoria utiliza el mismo directorio y el mismo identificador de agente.

```python
from brainhouse import Agent, House

house = House("data")
with Agent(house.apartment("alice")) as alice:
    alice.learn("Kestrel launches on Tuesday.")

with Agent(house.apartment("alice")) as alice:
    print(alice.recall("Kestrel")[0]["text"])
    # Kestrel launches on Tuesday.
```

## Decisiones en grupo

Cada agente recibe una función que acepta la etapa y el mensaje y devuelve texto. Puedes conectar tu propio cliente de modelos o usar respuestas predefinidas.

| Etapa | Información que recibe cada participante |
| --- | --- |
| Propuesta | La tarea, sus propios recuerdos pertinentes y los resultados de sus herramientas. |
| Crítica | Cada agente revisa las propuestas de los demás. |
| Revisión | El autor recibe su propuesta y los comentarios sobre ella. |
| Síntesis | El árbitro recibe la tarea y las versiones finales. Cada agente guarda el episodio en su base de datos. |

Una ronda con tres agentes requiere **13 llamadas** a las funciones de respuesta. [Interfaz y ejemplo en inglés](docs/council.md).

## Límites

BrainHouse es una biblioteca experimental para aplicaciones pequeñas de Python en entornos de confianza. Cada consulta recorre la base local y compara palabras y pares de palabras mediante una función hash. Puede omitir paráfrasis o devolver coincidencias irrelevantes.

**Empieza con un directorio nuevo.** La codificación de vectores ha cambiado desde el prototipo original. No hay migración automática.

Cada agente consulta su propio archivo. El código con acceso al sistema de archivos podría leer otras bases y el modelo podría incluir información local en una propuesta compartida. Usa datos ficticios para las pruebas.

[Almacenamiento](docs/storage.md) · [Guía de desarrollo](CONTRIBUTING.md) · [Licencia MIT](LICENSE)
