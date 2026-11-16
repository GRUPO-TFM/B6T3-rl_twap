# RL aplicado a algoritmos de ejecución

Práctica del bloque 6 del MIAX: completar un simulador de ejecución de órdenes y entrenar agentes de aprendizaje por
refuerzo (Double DQN) que deciden, cada 5 segundos, si comprar un título o esperar. El enunciado está en
[`ejercicios_taller_rl.docx`](ejercicios_taller_rl.docx).

## Dónde está cada ejercicio

| Ejercicio | Notebook principal (exposición) | Material complementario | Guía de estudio |
| --- | --- | --- | --- |
| 1 · Entorno y algoritmo de RL completos | [`ejercicios/ej1_execution_lab.ipynb`](ejercicios/ej1_execution_lab.ipynb) | [`ejercicios/ej1_desarrollo_tecnico.ipynb`](ejercicios/ej1_desarrollo_tecnico.ipynb) | [`docs/ejercicio_1_entorno_rl.md`](docs/ejercicio_1_entorno_rl.md) |
| 2 · Un TWAP aprendido con RL | [`ejercicios/ej2_twap.ipynb`](ejercicios/ej2_twap.ipynb) | — | [`docs/ejercicio_2_twap.md`](docs/ejercicio_2_twap.md) |

### Ejercicio 1: dos notebooks

- **`ej1_execution_lab.ipynb` es el notebook principal.** Es el notebook del taller resuelto paso a paso: rellena los
  bloques 1–13 de `BestExecutionEnv` con la recompensa de precio del enunciado, construye el TWAP, entrena un Double DQN
  y ejecuta los dos sobre la misma orden. Su sección final, «Mejoras y experimentos de la PR #1», retoma el desarrollo
  técnico.
- **`ej1_desarrollo_tecnico.ipynb` es el desarrollo técnico.** Escribe los módulos de `src/` con las mejoras (VWAP sin
  bloques, recompensa en pb por fracción de la orden, penalización por pendiente y exploración adaptativa), hace la
  búsqueda de hiperparámetros y entrena los pesos `ejercicios/resultados/ej1_ddqn.weights.h5`.

### De qué parte el ejercicio 2

El ejercicio 2 **no** parte del entorno definido dentro del notebook principal, sino de los **módulos de `src/` del
desarrollo técnico**:

| Ejercicio 2 | Hereda de |
| --- | --- |
| `src/envs/twap_env.py` · `TwapEnv` | `src/envs/best_execution_env.py` · `BestExecutionEnv` |
| `src/agents/twap_agents.py` · `TwapDDQNAgent` | `src/agents/baselines.py` · `FastDDQNAgent` |
| `src/training/ej2.py` | `src/training/ej1.py` (llenado del buffer, entrenamiento y evaluación) |

No es una herencia incorrecta: el notebook principal adopta esos mismos módulos como versión mejorada en su sección
final, y el ejercicio 2 sustituye la recompensa por completo.

**Ojo al hablar del «agente del ejercicio 1».** Cuando el ejercicio 2 compara con él (§8.1 y §8.6), usa el agente
ajustado del desarrollo técnico (γ = 0,999), que **espera y compra al final**. El DDQN básico de la primera pasada del
notebook principal hace lo contrario: **compra al principio**. Los dos fallan en lo mismo, no reparten la orden, y de
ahí parte el ejercicio 2.

## Estructura del repositorio

| Ruta | Contenido |
| --- | --- |
| `ejercicios/` | Notebooks resueltos de cada ejercicio, `requirements.txt` y `resultados/` (CSV de experimentos y pesos entrenados) |
| `src/envs/` | Entornos: `best_execution_env.py` (ejercicio 1), `twap_env.py` y `twap_tracking_env.py` (ejercicio 2) |
| `src/agents/` | `dqn.py` (DDQN del taller), `baselines.py` (TWAP, aleatorio y DDQN acelerado) y `twap_agents.py` (ejercicio 2) |
| `src/training/` | Bucles y experimentos: `ej1.py`, `grid_ej1.py`, `ej2.py` y `ej2_differential.py` |
| `src/report/` | `plot_results`, el gráfico de ejecución del taller |
| `workshop/` | Material original del profesor, sin resolver: `execution_lab.ipynb` y `execution_lab-step_by_step.ipynb` |
| `eda/` | Análisis exploratorio de los datos (`01_EDA_datos.ipynb`) |
| `data/` | Libros de órdenes de Repsol y Santander agrupados cada 5 s. `new_version/` es la versión compatible con pandas ≥ 2 |
| `docs/` | Apuntes de clase, consejos del profesor y guías de estudio de cada ejercicio |
| `images/` | Imágenes de referencia del enunciado |
| `guia-visual-rl-twap.html` | Guía visual de la práctica |
| `dockerfiles/`, `.devcontainer/` | Contenedor original del taller |

## Cómo ejecutar los notebooks

Los notebooks de `ejercicios/` usan TensorFlow ≥ 2.16 (Keras 3). Desde la raíz del repositorio:

```bash
python -m pip install -r ejercicios/requirements.txt
```

El devcontainer de `dockerfiles/` es el del taller original e instala TensorFlow 2.5, que no lee el formato de pesos
`.weights.h5` de Keras 3, así que no sirve para los ejercicios resueltos.

## Historial de la estructura

Hasta noviembre de 2026, el notebook principal del ejercicio 1 estaba en `workshop/execution_lab.ipynb`, encima de la
plantilla del profesor, y el desarrollo técnico se llamaba `ejercicios/ej1_entorno_rl.ipynb`. Como era el único
notebook del ejercicio 1 dentro de `ejercicios/`, era fácil tomarlo por el principal. Ahora los dos están en
`ejercicios/` con nombres que dicen su papel, y `workshop/` vuelve a tener la plantilla original sin resolver.
