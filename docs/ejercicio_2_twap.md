# Ejercicio 2 · Aprender una política de ejecución TWAP

El agente principal usa el Double DQN del ejercicio 1 con una recompensa que penaliza la distancia al calendario TWAP. En el panel de 150 órdenes de Repsol completó todas y quedó a **0,535 puntos porcentuales** del plan continuo, en promedio. El notebook incluye la calibración de Javier y un apéndice reproducible que compara esa política con el DDQN de recompensa diferencial. [Notebook ejecutado](../ejercicios/ej2_twap.ipynb) · [Guía del ejercicio 1](ejercicio_1_entorno_rl.md)

## Guion para la exposición · unos 3 minutos

1. **Puente desde el ejercicio 1 (30 s).** Abre el gráfico de las tres políticas de la sección 8. El DDQN de precio concentra sus compras y el TWAP las reparte. Aquí queremos que la red aprenda a repartirlas.
2. **Decisión de diseño (45 s).** El estado contiene las fracciones de tiempo y volumen restantes. Cada cinco segundos se decide entre esperar o comprar un título. Penalizamos la distancia al volumen que tocaría llevar ejecutado después de actuar. Usa la diagonal y el detalle de las compras para enseñar cómo se lee esa distancia.
3. **Evidencia y calibración (60 s).** Enseña las órdenes de distintos plazos y tamaños y las curvas sin exploración. Explica cómo se eligieron γ = 0,50 y el buffer de 50.000, qué pasó con γ altos y por qué se cobra la desviación restante al terminar antes.
4. **Alternativa probada (45 s).** Abre el apéndice. Ambas recompensas completan las mismas 150 órdenes y su error medio difiere en alrededor de 0,01 pp. Elegimos la recompensa directa por su sencillez y por la amplitud de sus pruebas de calibración.

El profesor pide explicar las decisiones, justificar los hiperparámetros y enseñar el comportamiento de la política. El notebook contiene los detalles de cada ensayo para responder preguntas. [Enunciado](../ejercicios_taller_rl.docx) · [Consejos del profesor](consejos_practica_rl_ejecucion.md)

## De qué ejercicio 1 parte

El ejercicio 1 tiene dos notebooks: el principal, [ej1_execution_lab.ipynb](../ejercicios/ej1_execution_lab.ipynb), que resuelve el taller paso a paso, y el [desarrollo técnico](../ejercicios/ej1_desarrollo_tecnico.ipynb). El ejercicio 2 hereda de los módulos de `src/` del desarrollo técnico: `TwapEnv` extiende `BestExecutionEnv` (VWAP sin bloques y exploración adaptativa), `TwapDDQNAgent` extiende `FastDDQNAgent` y los bucles salen de `src/training/ej1.py`. El notebook principal adopta esos mismos módulos como versión mejorada en su sección final, así que la base es la misma.

Cuando el notebook del ejercicio 2 compara con «el agente del ejercicio 1» (secciones 8.1 y 8.6), usa los pesos `ej1_ddqn.weights.h5` del agente ajustado del desarrollo técnico (γ = 0,999), que **espera y compra al final**. El DDQN básico de la primera pasada del notebook principal hace lo contrario y compra al principio. Al presentar el puente entre los dos ejercicios, conviene decir de cuál se habla: los dos fallan en lo mismo, no reparten la orden.

## Estado, acciones y recompensa principal

| Decisión | Motivo |
| --- | --- |
| Tiempo y volumen restantes como fracciones | Su diferencia indica cuánto se adelanta o retrasa el agente. El precio y el día quedan fuera del estado porque el objetivo es reproducir un calendario. |
| Esperar o comprar un título al mejor precio vendedor | Conserva las hijas unitarias y los supuestos de impacto y costes de transacción nulos. En el agente principal la red decide desde el primer paso. |
| Penalizar la distancia al plan después de actuar | Da una señal inmediata sobre la acción, usa una escala relativa al tamaño de la orden y permite explicar el objetivo con una sola penalización. |
| Contabilizar todos los pasos del horizonte | Completar pronto no elimina la desviación futura. Si faltan compras al vencer, el error del último paso ya refleja el volumen pendiente. La evaluación distingue las compras voluntarias del eventual registro de ejecución forzada. |
| TWAP del taller y TWAP de redondeo | El primero es el benchmark del ejercicio. El segundo redondea el volumen acumulado ideal a títulos enteros y permite medir cuánto margen queda para acercarse a la recta. |

Si $Q$ es la cantidad de títulos y $H$ el plazo, tras $t$ pasos el objetivo acumulado es $Qt/H$. Si llevamos $q_t$ títulos, la recompensa es $-100|q_t/Q-t/H|$. Las unidades son puntos porcentuales del volumen de la orden. Al terminar antes se suma, en la transición terminal, la penalización de los pasos restantes descontada con el mismo γ del agente. [Entorno principal](../src/envs/twap_env.py) · [Agentes](../src/agents/twap_agents.py)

## Calibración de la política principal

El barrido de γ compara seis valores. El de memoria compara tres capacidades a γ = 0,50. Cada configuración usa 300 episodios y tres semillas. Se evalúa sin exploración cada 20 episodios sobre 20 órdenes fijas y al final sobre 150 órdenes de la partición de entrenamiento.

- **Descuento.** γ de 0 a 0,90 produjo errores medios parecidos y órdenes completas en las tres semillas. Con γ = 0,95 puntúan cerca de la recta pero dos semillas dejan órdenes incompletas. Con 0,99 y 0,999 el comportamiento empeora mucho. Se eligió γ = 0,50 como descuento corto que conserva la estimación de valor futuro.
- **Memoria y exploración.** Con 5.000 transiciones el error medio fue de 0,583 pp, con 50.000 de 0,545 pp y con 150.000 de 0,536 pp. La diferencia entre los dos tamaños mayores se midió con tres semillas. Se eligieron 50.000, unas 100 órdenes de 500 pasos, con 12.500 interacciones de precarga. ε baja de 1 a 0,05 durante la primera mitad del entrenamiento.
- **Final anticipado.** A γ = 0,50, la diferencia entre cobrar o no la desviación restante fue pequeña. A γ = 0,90, el error medio subió de 0,550 a 0,769 pp al quitar ese término. Esto muestra por qué conviene examinar juntos descuento y recompensa terminal.
- **Parámetros fijos.** Se conservan Adam con α = 0,001, dos capas de 64 neuronas, lotes de 32 y el ciclo de actualizaciones del ejercicio 1. Las curvas de evaluación sin exploración permiten comprobar cuándo se consolida el comportamiento; 300 episodios dan margen para las semillas más lentas.

[Resultados de γ](../ejercicios/resultados/ej2_gamma.csv) · [Resultados de memoria](../ejercicios/resultados/ej2_buffer.csv) · [Resultados del final anticipado](../ejercicios/resultados/ej2_tail.csv)

## Apéndice · Recompensa diferencial y comparación emparejada

La alternativa de la PR #3 usa el error absoluto en títulos de la acción elegida menos el menor error que se podía alcanzar al esperar o comprar en ese paso. A esa diferencia le añade un coste pequeño por la distancia al plan. Incluye una penalización por volumen pendiente al vencer y suma el coste de distancia restante si la orden acaba antes. Conserva la compra inicial del agente del taller. [Entorno diferencial](../src/envs/twap_tracking_env.py)

El piloto repitió una orden durante **24 episodios** y la completó con **0,634 pp** de error. Después se probaron cinco configuraciones con dos semillas y 72 episodios por ensayo, evaluando cada 12 sin exploración. Se eligió el checkpoint del **episodio 48**, semilla 84, con **γ = 0,90**, **24.000 transiciones** de capacidad y **0,596 pp** en su panel de calibración. [Calibración diferencial](../ejercicios/resultados/ej2/calibration.csv) · [Selección de pesos](../ejercicios/resultados/ej2/selection.json)

| Política | Órdenes completas | MAE medio | Peor MAE por orden |
| --- | ---: | ---: | ---: |
| DDQN de recompensa directa | 150/150 | 0,535 pp | 0,797 pp |
| DDQN de recompensa diferencial | 150/150 | 0,546 pp | 0,833 pp |

La tabla usa los pesos publicados de cada entrenamiento y las mismas combinaciones de día, hora, plazo y tamaño. El gráfico del apéndice muestra una orden completa y amplía un tramo. El resultado compara políticas completas, con diferencias de configuración y en la regla de primera compra. La diferencia de 0,01 pp no permite atribuir una ventaja a la recompensa por sí sola. El MAE mide seguimiento temporal. Para estudiar precio, la sección 8 del notebook compara por separado el slippage de la política principal y el TWAP.

## Reproducir las salidas

Desde la raíz del repositorio:

```bash
python -m pip install -r ejercicios/requirements.txt
python -m nbconvert --to notebook --execute --inplace ejercicios/ej2_twap.ipynb
```

Por defecto, el notebook carga los pesos publicados de la política principal (`ej2_ddqn.weights.h5`) y el historial de su entrenamiento (`ej2_train_history.csv` y `ej2_train_curve.csv`). Después lee los CSV de calibración y reconstruye la comparación final con los dos archivos de pesos publicados. Así da las mismas cifras en cualquier máquina, y coinciden con los textos de lectura y con el apéndice. TensorFlow no entrena de forma idéntica en otro hardware: con la misma semilla, otra máquina obtuvo 0,544 pp en lugar de 0,535.

Para entrenar la política principal desde cero (menos de 1 minuto), pon `REENTRENAR = True` en la celda de la sección 7. Esa ejecución sobrescribe los pesos y el historial.

Para regenerar los experimentos de calibración o volver a entrenar la alternativa desde cero:

```bash
python -m src.training.ej2 --exp gamma --workers 3
python -m src.training.ej2 --exp buffer --workers 3
python -m src.training.ej2 --exp tail --workers 3
python -m src.training.ej2_differential --workers 3
```

El último comando actualiza los pesos y los CSV de la variante diferencial en [su directorio de resultados](../ejercicios/resultados/ej2/). Para recuperar la comparación publicada tras experimentar con otros pesos, recupera los archivos de la revisión entregada. Diferencias de versiones de TensorFlow y hardware pueden cambiar ligeramente los resultados al reentrenar.
