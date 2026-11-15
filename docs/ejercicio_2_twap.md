# Ejercicio 2 · Aprender una política de ejecución TWAP

El DDQN del ejercicio 2 completó las **24 órdenes de Repsol** del panel de exposición. Su error medio de seguimiento fue de **0,57 puntos porcentuales del volumen de la orden**, frente a 27,89 pp para el DDQN del ejercicio 1. En el notebook se pueden ver las trayectorias completas y la evidencia que usamos para elegir la configuración. [Notebook del ejercicio 2](../ejercicios/ej2_twap.ipynb)

## Guion para la exposición · unos 3 minutos

1. **Objetivo (30 s).** «Una orden de 50 títulos en 500 pasos exige una compra cada 10 pasos en promedio. El agente anterior optimizaba el precio relativo al VWAP del episodio. En este apartado queremos que el DDQN aprenda el ritmo de un TWAP».
2. **Una orden, tres políticas (45 s).** Abre la primera figura. Explica los ejes en porcentajes y señala la diagonal y las compras de un título. En la orden de 42 títulos y 439 pasos, el DDQN anterior espera y concentra las compras. El nuevo sigue la diagonal con un error medio de 0,62 pp y acaba al 98,86 % del plazo.
3. **Qué aprende y cómo (45 s).** «El estado contiene el tiempo que queda y el volumen pendiente, ambos como fracciones. El agente decide si espera o compra un título. Tras actuar, premiamos acercarse al volumen acumulado que tocaría en ese paso y penalizamos dejar títulos pendientes». Si hace falta, usa el ejemplo de 5,3 y 5,8 títulos de la sección de recompensa.
4. **Variación y calibración (60 s).** Enseña la cuadrícula con cuatro días y la tabla de 24 órdenes. «Con exploración desactivada, las 24 se completan y el error medio es 0,57 pp. Probamos cinco combinaciones de descuento y buffer con dos semillas. Elegimos γ = 0,90 y 24.000 transiciones entre los ensayos con descuento positivo. El mejor checkpoint de esa configuración fue el del episodio 48 en la semilla 84».

El curso reserva 10–15 minutos para la exposición de todo el grupo, sin diapositivas. Las dos primeras figuras permiten presentar el resultado directamente desde el notebook. La tabla de calibración y la curva de aprendizaje quedan a mano para las preguntas. [Consejos del profesor](consejos_practica_rl_ejecucion.md)

## Punto de partida

El desarrollo del ejercicio 1 aporta la referencia técnica y los pesos del agente anterior. El cuaderno del taller muestra el flujo paso a paso y contiene un apéndice con la comparación contra TWAP. El ejercicio 2 tiene su propio notebook e importa del código compartido el entorno, el DDQN y el bucle de entrenamiento. [Desarrollo del ejercicio 1](../ejercicios/ej1_entorno_rl.ipynb) · [Notebook del taller](../workshop/execution_lab.ipynb)

La guía del ejercicio 1 recorre las salidas del taller y distingue la demostración básica del modelo guardado que usamos como referencia aquí. [Guía del ejercicio 1](ejercicio_1_entorno_rl.md)

| Decisión | Justificación |
| --- | --- |
| Repsol, instantáneas de cinco segundos y compras agresivas de un título | Es el mismo simulador del ejercicio 1. Con impacto y costes nulos, la decisión relevante para replicar TWAP es cuándo comprar. |
| Estado con fracción de tiempo restante y fracción de volumen pendiente | Su diferencia indica el adelanto o retraso respecto al plan. La normalización permite usar la misma entrada en plazos y tamaños distintos. |
| Double DQN con dos capas ocultas de 64 neuronas | Reutilizamos el aprendizaje, la red objetivo y el replay buffer del ejercicio 1. Los pesos del ejercicio 2 se inicializan al azar en cada ensayo. |
| Primera compra automática de ambos DDQN | La regla viene del agente del taller. La red decide desde el segundo paso. Esta convención se conserva también en la comparación. |
| TWAP determinista y DDQN anterior como referencias | El primero muestra la trayectoria de una regla de ritmo fijo. El segundo muestra la política aprendida con el objetivo de precio del ejercicio 1. |

## Recompensa

Sea $Q$ el volumen de la orden, $H$ el número de pasos y $q$ el número de títulos ejecutados antes del paso $t$. Al cerrar ese paso, el objetivo continuo es $q_t^*=Q\,t/H$. Las acciones $a=0$ y $a=1$ dejan un error en títulos de $e_a=|q+a-q_t^*|$. La recompensa es

$$
r_t=-\bigl(e_a-\min(e_0,e_1)\bigr)-0{,}05\,\frac{e_a}{Q}.
$$

El primer término mide el exceso de error respecto a lo mejor que se podía hacer en ese paso. Da una señal inmediata sobre qué acción acerca más a la línea desde el estado actual. El segundo conserva una penalización por la distancia acumulada. Si llevamos cinco títulos y el objetivo es 5,3, esperar deja un error de 0,3 y comprar lo eleva a 0,7. Cuando el objetivo es 5,8, comprar deja un error de 0,2 y esperar lo deja en 0,8.

Al vencer el plazo añadimos $-(Q-q_H)/Q$ si quedan títulos pendientes. El simulador registra ese volumen por separado y la métrica solo acredita las compras decididas por la política. Si se completa la orden en $T<H$, se cobra en ese paso la suma de los costes absolutos que quedarían a partir de $T+1$. Con $k=H-T$, ese cargo es $-0{,}05\,k(k-1)/(2H)$. La misma lógica de horizonte completo se aplica al medir el error. [Implementación de la recompensa](../src/envs/twap_tracking_env.py)

La señal usa la recta continua, calculada a partir de volumen y plazo. El entrenamiento recoge transiciones del propio agente mediante exploración ε-greedy. El TWAP determinista sirve como referencia para las figuras.

## Calibración y elección del checkpoint

El piloto repitió una orden de un día durante 24 episodios. Alcanzó un error medio de 0,634 pp y completó la orden. Los ensayos siguientes variaron fecha, hora, tamaño y duración. Entrenamos cinco configuraciones con las semillas 42 y 84, durante 72 episodios cada una. El historial contiene 744 episodios contando el piloto.

Cada 12 episodios medimos la política sin exploración en las mismas 12 órdenes de calibración. Elegimos el mejor checkpoint de cada semilla por una puntuación que suma el MAE y 0,25 veces el volumen pendiente medio en pp. Todos los checkpoints que acabaron seleccionados completaron las órdenes del panel, por lo que en esta tabla la puntuación coincide con el MAE.

| γ | Capacidad del buffer | MAE, media de dos semillas |
| ---: | ---: | ---: |
| 0 | 8.000 | 0,5901 pp |
| 0,50 | 8.000 | 0,6020 pp |
| 0,90 | 8.000 | 0,6118 pp |
| 0,99 | 8.000 | 0,6256 pp |
| **0,90** | **24.000** | **0,5961 pp** |

- **Descuento.** γ = 0 aísla la recompensa inmediata y obtuvo el menor error medio de la tabla. Elegimos entre los γ positivos para entregar un agente que incorpora el valor futuro con Double DQN. Con γ = 0,90, lo que ocurre diez pasos después pesa aproximadamente 0,35. Es una referencia razonable para órdenes de alrededor de una compra cada diez pasos.
- **Buffer.** Pasar de 8.000 a 24.000 transiciones con γ = 0,90 redujo el error medio de 0,6118 a 0,5961 pp. Las dos capacidades representan aproximadamente 16 y 48 órdenes de 500 pasos. Un buffer largo conserva más experiencias de distintos estados mientras cambia la exploración. La mejora observada es de 0,0157 pp y se basa en dos semillas.
- **Red y optimización.** Mantuvimos Adam con α = 0,001 y dos capas de 64 neuronas, como en el DDQN de referencia. Fijamos lotes de 32 transiciones, una actualización cada ocho pasos y una copia a la red objetivo cada 80. Estas decisiones se mantuvieron fijas para comparar γ y buffer.
- **Exploración y duración.** ε baja de 1 a 0,05 durante aproximadamente el primer 65 % del presupuesto. En los pasos exploratorios se conserva la probabilidad de compra adaptativa según títulos pendientes y tiempo restante. Con el buffer de 24.000, la semilla 42 obtuvo su mejor checkpoint en el episodio 72 y la 84 en el 48. Usamos este último, con un error de calibración de 0,5957 pp.

[Resultados por configuración](../ejercicios/resultados/ej2/calibration.csv) · [Checkpoint seleccionado](../ejercicios/resultados/ej2/selection.json)

## Cómo leer los resultados

El panel de exposición usa 24 órdenes emparejadas de 17 días de Repsol, con 24 instantes de inicio distintos, entre 400 y 593 pasos y de 34 a 73 títulos. Se genera con otra semilla que el panel de calibración. Ambos se muestrean del conjunto de entrenamiento disponible. En cada orden, las tres políticas reciben el mismo día, hora, plazo y volumen. Los DDQN actúan sin exploración.

La métrica principal es la distancia absoluta media a la diagonal, desde el primer paso hasta el vencimiento. Si la orden acaba antes, la curva se mantiene en el 100 % hasta el final del plazo. También registramos si la política completa la orden por sí misma.

| Política | MAE medio | Peor MAE por orden | Órdenes completas |
| --- | ---: | ---: | ---: |
| TWAP determinista | 0,874 pp | 1,252 pp | 24/24 |
| DDQN, ejercicio 1 | 27,888 pp | 28,380 pp | 24/24 |
| DDQN, ejercicio 2 | 0,5715 pp | 0,827 pp | 24/24 |

El TWAP determinista y el DDQN implementan calendarios discretos distintos. Que el DDQN quede más cerca de la diagonal según este MAE describe el seguimiento de la referencia continua en estas órdenes. La tabla mide la trayectoria temporal, mientras que el precio y el deslizamiento corresponden a otra evaluación. El contraste con el ejercicio 1 compara dos políticas entrenadas con objetivos y configuraciones distintos. La evidencia se limita a la variación de órdenes de este activo dentro de la partición de entrenamiento.

## Reproducción

Desde la raíz del repositorio, en un entorno de Python con TensorFlow compatible, instala las dependencias y ejecuta el notebook con los pesos guardados:

```powershell
python -m pip install -r ejercicios/requirements.txt
python -m nbconvert --to notebook --execute --inplace ejercicios/ej2_twap.ipynb
```

La ejecución habitual reconstruye las tres políticas, vuelve a simular el panel y produce las figuras. Usa `data/new_version/rep_data.pkl`, los pesos del ejercicio 1 y los ficheros de `ejercicios/resultados/ej2`.

Para repetir el piloto, la calibración y el entrenamiento desde cero:

```powershell
python -m src.training.ej2 --workers 3
python -m nbconvert --to notebook --execute --inplace ejercicios/ej2_twap.ipynb
```

El comando de entrenamiento vuelve a generar `ddqn.weights.h5`, `calibration.csv`, `learning.csv` y `selection.json`. Se puede usar `--workers 1` para ejecutarlo en serie o activar `REENTRENAR = True` en la primera celda del notebook y ejecutarlo entero. Las semillas de entrenamiento y de cada panel se fijan en el código. Las versiones de TensorFlow y el hardware pueden producir diferencias numéricas. [Código del experimento](../src/training/ej2.py)
