# physicalAI: inspección visual multiagente con coste controlado

Un modelo de visión **barato** (Claude Haiku 5.5) mira todas las piezas de una línea de inspección
simulada y dice si son normales o defectuosas. Cuando duda, un **router** escala el caso a un
verificador **potente** (Claude Sonnet 5.5). Un tope de presupuesto por lote limita el gasto.

**Tesis:** barato por defecto, caro solo cuando hace falta.

## Resultado principal

![Acierto frente a coste](docs/pareto.png)

En 600 imágenes de evaluación, con los umbrales elegidos en calibración (`lo = 0,2`, `hi = 0,5`):

| Estrategia | Acierto | Coste por 1.000 decisiones | Escaladas |
|---|---|---|---|
| Haiku solo | 78,8 % | 0,14 USD | 0 % |
| **Router** | **86,0 %** | **0,99 USD** | **30 %** |
| Sonnet solo | 86,6 % | 2,87 USD | 100 % |

El router iguala a Sonnet (diferencia de -0,6 puntos, intervalo del 95 % de -2,0 a +0,8) con el 35 %
de su coste. Detalle, método y cautelas en [docs/RESULTS.md](docs/RESULTS.md).

## Panel de demostración

```bash
python -m api.main --mode replay    # sin red, sin clave de API y sin coste
```

Abre `http://127.0.0.1:8000/`. Muestra pieza a pieza qué decide cada agente, el coste acumulado
frente a usar siempre Sonnet y un deslizador de umbrales que recalcula al instante las métricas de
las 600 piezas de evaluación. El modo `--mode live` llama a la API de verdad (necesita `.env` y el
dataset descargado; gasta dinero, con tope configurable).

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows
pip install -e ".[dev]"
```

Requiere Python 3.11 o superior. Para el modo en directo, copia `.env.example` a `.env` y rellena
tus claves (nunca se suben al repositorio).

## Reproducir los resultados

```bash
python data/download_visa.py        # descarga VisA (1,9 GB) en data/raw/
python -m eval.subset               # selección fija de imágenes (semilla 7)
python -m eval.baseline --model cheap --prompt v2     # llama a la API (unos 0,1 USD)
python -m eval.baseline --model strong --prompt v2    # llama a la API (unos 2 USD)
python -m eval.sweep --out docs/pareto.png            # barrido de umbrales, sin API
python -m eval.export_replay        # regenera el paquete del panel, sin API
pytest -q && ruff check .
```

## Estructura

| Ruta | Contenido |
|---|---|
| `agents/` | Visión, verificador, router con presupuesto, reportero, orquestador y modo replay |
| `eval/` | Selección de imágenes, baselines, barrido de umbrales y gráficas |
| `api/` | Servidor FastAPI del panel |
| `web/` | Panel (HTML, CSS y JavaScript sin compilar) y paquete de replay con 60 fotos |
| `data/` | Solo el script de descarga; las imágenes del dataset no se suben |
| `docs/` | Resultados y gráficas |
| `tests/` | Tests |

## Dataset y atribución

Fotos del dataset [VisA](https://github.com/amazon-science/spot-diff) (Amazon), licencia
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zou et al., *SPot-the-Difference
Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022. En `web/replay/img/`
hay 60 fotos reducidas para el panel sin conexión; el detalle de los cambios está en
[web/replay/ATRIBUCION.md](web/replay/ATRIBUCION.md). Los autores no avalan este proyecto.

## Licencia

Código: MIT (ver `LICENSE`). El dataset conserva su propia licencia.
