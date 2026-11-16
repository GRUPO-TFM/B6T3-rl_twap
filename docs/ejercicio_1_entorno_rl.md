# Ejercicio 1 · Entrenar y ejecutar un agente de RL

El ejercicio consiste en completar el entorno del taller, entrenar un Double DQN y comprobar que puede ejecutar una orden. La demostración del taller enfrenta al DDQN básico y al TWAP en una misma orden de **57 títulos**. Ambos la completan, pero el DDQN compra en los primeros 57 pasos y el TWAP reparte las compras hasta el paso 455. Esa diferencia de ritmo da pie al ejercicio 2. [Notebook principal](../ejercicios/ej1_execution_lab.ipynb)

## Guion para la exposición · unos 3 minutos

1. **Qué decide el agente (30 s).** «Una orden CARE fija cuántos títulos hay que comprar y en cuánto tiempo. Cada cinco segundos, el agente observa qué fracción del plazo y del volumen queda. Puede esperar o comprar un título al mejor precio vendedor».
2. **Cómo comprobamos el entorno (45 s).** Abre las salidas de *Estado*, *VWAP del episodio* y *Parada*. Explica el ejemplo con el 50 % del tiempo y el 60 % del volumen pendientes, el VWAP ponderado por volumen y las dos formas de acabar. Son comprobaciones pequeñas que dejan ver qué hace cada pieza.
3. **Cómo sabemos que entrenó (45 s).** Enseña la tabla de *Train Algo*. «Llenamos la memoria, recogimos transiciones y actualizamos la red principal y la red objetivo. En 40 episodios hubo 8.254 pasos, 257 actualizaciones DDQN y 25 sincronizaciones». Señala el retorno y el porcentaje ejecutado como dos lecturas distintas.
4. **Qué aprendió (60 s).** Abre el gráfico de volumen acumulado de *Plot Results*. Compara el tramo donde compra cada política y, si preguntan por el precio, enseña la tabla de esa ventana. Menciona que el modelo del apéndice es otro entrenamiento y que su comparación en 300 órdenes da una lectura más amplia. Cierra con la pregunta del ejercicio 2: «¿Qué recompensa habría que darle al DDQN para que aprendiera el ritmo del TWAP?».

El guion deja el apéndice y el desarrollo técnico a mano para preguntas. La exposición del grupo dura 10–15 minutos y se hace desde los notebooks. [Consejos del profesor](consejos_practica_rl_ejecucion.md) · [Guía del ejercicio 2](ejercicio_2_twap.md)

## Qué abrir y cómo leerlo

| Salida del notebook principal | Qué comprobar al estudiarla |
| --- | --- |
| **Datos y bloques 1–3:** tablas de sesiones, ventana y observación | Repsol se separa por fechas en 60 días de entrenamiento, 30 de validación y 30 de test. La orden dura de 400 a 600 pasos y su volumen se obtiene de una proporción entre 7,5 % y 12,5 % del plazo, truncada a títulos enteros. Las 60 observaciones previas reservadas como historial quedan fuera del plazo de ejecución. |
| **Bloques 4–9:** VWAP, recompensa y acciones | En el ejemplo de mercado, 4 títulos a 100 € y 6 a 102 € dan un VWAP de 101,20 €. Los intervalos sin volumen no alteran la media. Esperar aporta cero recompensa y mantiene el VWAP propio. Comprar incrementa el volumen en un título y actualiza el VWAP propio. |
| **Bloques 10–13 y «Ensamblar y probar el entorno»** | El episodio termina al completar la orden o vencer el plazo. Las pruebas ejercitan ambos casos, incluido llegar al final con volumen pendiente. La salida con un 10,31 % de compras comprueba el muestreo aleatorio frente a un objetivo del 10 %, distinto del valor de ε. |
| **«Recolección de los Episodios para el Buffer» y «Train Algo»** | La memoria inicial tiene 4.096 transiciones, ambas acciones y 8 terminales. La tabla y las curvas muestran que se ejecutó el entrenamiento. Relaciona la caída de ε con los cambios de conducta y lee el MSE como error de ajuste de los objetivos Q. |
| **«Plot Results»** | La tabla y el gráfico de volumen acumulado muestran cuánto, cuándo y a qué precio compra cada política en la misma orden. Abre primero el gráfico de volumen para explicar el ritmo y después la tabla para comentar el precio. |
| **«Mejoras y experimentos de la PR #1»** | Sigue el efecto del filtro de bloques, la penalización por incumplimiento y la exploración adaptativa. Las tablas de rejilla, duración y neuronas son material de apoyo para explicar cómo se entrenó el modelo guardado. |

La exposición sigue [ej1_execution_lab.ipynb](../ejercicios/ej1_execution_lab.ipynb), el taller resuelto paso a paso. Para profundizar, [ej1_desarrollo_tecnico.ipynb](../ejercicios/ej1_desarrollo_tecnico.ipynb) desarrolla los experimentos con más detalle, incluidas las curvas del entrenamiento final, la comparación emparejada por partición y el mapa de la política.

La plantilla sin resolver del profesor sigue en [workshop/execution_lab.ipynb](../workshop/execution_lab.ipynb). El ejercicio 2 hereda de los módulos de `src/` que escribe el desarrollo técnico; el [README](../README.md#de-qué-parte-el-ejercicio-2) explica la relación.

## Entorno, recompensa y aprendizaje

| Decisión | Justificación |
| --- | --- |
| Dos fracciones de estado | El tiempo restante se divide por la duración pactada y el volumen pendiente por el tamaño inicial de la orden. A mitad del plazo con el 60 % pendiente, el estado es $[0{,}50;\ 0{,}60]$. Las fracciones permiten interpretar órdenes de distinto tamaño y duración. |
| Esperar o comprar un título al *ask1* | Fijar el tamaño de cada hija y usar el libro histórico acota el problema al momento de ejecución. El simulador supone costes de transacción e impacto de mercado nulos. El agente del taller ejecuta la primera compra por regla y la red interviene a partir del segundo paso. |
| VWAP de mercado y VWAP propio | El primero pondera el precio de referencia de cada intervalo por el volumen negociado por el mercado. El segundo pondera los precios de las compras del agente por los títulos que ejecutó. Para una compra, un *slippage* positivo indica que se pagó más que el VWAP de referencia. |
| Recompensa básica de precio | Al comprar a precio $P_t$, el taller da $(VWAP_{\text{mercado}}-P_t)/VWAP_{\text{mercado}}$ y al esperar da cero. El simulador calcula la referencia con la ventana histórica del episodio. Las entradas de la red son tiempo y volumen. La versión básica deja en cero la recompensa terminal y registra el volumen ejecutado aparte. |
| Dos redes de Double DQN | En una transición no terminal, la red principal elige la mejor acción siguiente y la objetivo la valora. En una terminal solo se usa la recompensa observada. El *replay buffer* permite entrenar con lotes de experiencias recopiladas en distintos pasos. |

El ciclo es **reiniciar → elegir acción → avanzar el entorno → guardar transición → aprender cuando toca**. En la demostración básica se usan 40 episodios, γ = 0,99, Adam con α = 0,001, dos capas de 32 neuronas y lotes de 32. Se actualiza la red principal cada 32 pasos y se sincroniza la red objetivo cada 320. ε empieza en 1, baja a 0,05 durante los primeros 30 episodios y se desactiva la exploración al comparar políticas.

## Resultados de las dos demostraciones

### DDQN básico en una orden de test

El 4 de marzo de 2019 a las 15:05:40, ambas políticas ejecutaron una compra de 57 títulos en una ventana de 462 pasos. El VWAP de referencia fue de 15,1481 €. Se usó la misma ventana y la misma orden para ambas.

| Política | Títulos comprados | Paso al completar | VWAP propio | Slippage |
| --- | ---: | ---: | ---: | ---: |
| DDQN básico | 57/57 | 57 | 15,1478 € | −0,22 pb |
| TWAP | 57/57 | 455 | 15,1499 € | +1,17 pb |

En esa ventana concreta, el DDQN obtuvo un precio ligeramente mejor y concentró las compras al inicio. Para estudiar la calidad de precio de una política en varias órdenes, usa la comparación del modelo guardado.

### Modelo guardado del apéndice en 300 órdenes emparejadas de test

| Política | Órdenes completas | Slippage medio | Desviación del slippage | Mediana del plazo usado |
| --- | ---: | ---: | ---: | ---: |
| DDQN guardado | 100 % | 3,38 pb | 7,84 pb | 81,30 % |
| TWAP | 100 % | 2,07 pb | 2,76 pb | 98,31 % |

El DDQN guardado pagó **1,31 pb más** que TWAP en promedio en ese panel. El desarrollo técnico calcula la diferencia en **retorno** DDQN menos TWAP como −1,31 pb, con IC del 95 % de [−2,26; −0,35] pb. El signo cambia porque, en órdenes completas, el retorno sin descuento es el negativo del slippage. El modelo guardado tiende a esperar tras la compra inicial y a concentrar las siguientes compras antes del vencimiento. La demostración básica y el apéndice usan entrenamientos y recompensas distintos.

## Qué aporta el apéndice

- **Precio y volumen pendiente.** Se excluyen del VWAP los intervalos con más de 50.500 títulos como aproximación para operaciones de bloque. La recompensa se expresa en puntos básicos y se pondera por la fracción de orden que corresponde a cada compra. Al vencimiento, el volumen pendiente se valora al último *ask* y añade una penalización de 50 pb multiplicada por la fracción pendiente. Fíjate en el ejemplo de esperar siempre: registró 57 títulos forzados y un retorno de −51,32 pb.
- **Exploración.** La regla de compra exploratoria pasa de usar la proporción inicial de títulos por paso a usar la relación entre títulos pendientes y pasos restantes. En los mismos 50 episodios, el agente aleatorio completó 34 con la regla fija y 50 con la adaptativa. La regla cambia la acción que se sortea cuando se explora. El calendario de ε sigue dependiendo del número de episodios.
- **Entrenamiento.** La rejilla reúne 24 configuraciones y dos semillas por configuración, con selección en validación. El modelo guardado usa γ = 0,999, α = 0,001, un buffer de 100.000, dos capas de 64 neuronas y 400 episodios. En los ensayos de tamaño, 4 neuronas por capa ya completaban las órdenes y 64 dieron la menor dispersión de retorno entre las tres semillas evaluadas. Estos experimentos sirven de apoyo en el ejercicio 1. La calibración de la recompensa TWAP se aborda por separado en el ejercicio 2.

El código reutilizable está en [el entorno](../src/envs/best_execution_env.py), [los agentes de referencia](../src/agents/baselines.py) y [el ciclo de entrenamiento](../src/training/ej1.py). El apéndice usa \`FastDDQNAgent\`, que conserva el aprendizaje de Double DQN y acelera la inferencia con NumPy.

## Preguntas para repasar

1. **¿Qué significan un retorno positivo y un slippage positivo?** En la recompensa de precio, comprar por debajo de la referencia da recompensa positiva. Un slippage positivo indica un precio propio superior a la referencia; conviene comprobar también si se ejecutó toda la orden.
2. **¿Por qué se comparan políticas en la misma orden?** Así comparten día, hora, plazo, tamaño y mercado. Si cambias la ventana, el movimiento del precio puede explicar parte de la diferencia.
3. **¿Por qué completar la orden no demuestra que el agente aprendiera TWAP?** Completar se mide al final. La curva acumulada enseña si distribuyó la ejecución a lo largo del plazo.
4. **¿Por qué el MSE no sustituye al gráfico de ejecución?** Mide el ajuste a los objetivos Q en el lote. Para comprobar qué aprendió la política hay que ejecutarla sin exploración y mirar volumen, ritmo y precio.
5. **¿Qué diferencia hay entre ε y la probabilidad adaptativa de comprar?** ε decide cuándo se explora. Una vez elegida la exploración, la proporción de títulos pendientes por paso determina la probabilidad de comprar.

## Reproducir las salidas

Los notebooks ya contienen las salidas. Para regenerarlas, instala los requisitos desde la raíz del repositorio y ejecuta el notebook principal en el entorno seleccionado.

```bash
python -m pip install -r ejercicios/requirements.txt
python -m nbconvert --to notebook --execute --to notebook --output ej1_execution_lab_estudio.ipynb ejercicios/ej1_execution_lab.ipynb
```

El comando escribe una copia para el estudio junto al notebook principal. Para revisar el entrenamiento final y las pruebas del apéndice, abre el [desarrollo técnico](../ejercicios/ej1_desarrollo_tecnico.ipynb). Los CSV de rejilla, estabilidad y tamaños de red y los pesos del modelo guardado están en [resultados](../ejercicios/resultados/).
