=== portada ===
<div>
<div class="kicker">MIAX · Taller de aprendizaje por refuerzo aplicado a ejecución</div>
<h1>Ejercicio 2<br>Un TWAP aprendido con aprendizaje por refuerzo</h1>
<div class="sub">El notebook <code>ejercicios/ej2_twap.ipynb</code> celda a celda: código, salidas, razonamientos, comprobaciones y opiniones, en el mismo orden que el notebook.</div>
<div class="band">
<div><b>52</b>celdas reproducidas y comentadas</div>
<div><b>0,544 pp</b>distancia media del DDQN al plan</div>
<div><b>0,521 pp</b>óptimo teórico de la recompensa</div>
<div><b>γ = 0,5</b>buffer de 50.000 experiencias</div>
</div>
</div>
<div class="meta">
<div><b>Repositorio:</b> B6T3-rl_twap · rama <code>docs/ej2-notebook-explicado-pdf</code></div>
<div><b>Notebook comentado:</b> versión del commit <code>c464152</code> («Consolidar ejercicio 2 con comparación de recompensas»), con las salidas tal y como están guardadas. No se ha reejecutado nada para este documento.</div>
<div><b>Código fuente citado:</b> <code>src/envs/twap_env.py</code>, <code>src/agents/twap_agents.py</code>, <code>src/training/ej2.py</code> y sus dependencias del ejercicio 1.</div>
<div><b>Generado:</b> 16 de noviembre de 2026 con <code>docs/ej2_explicado/build_pdf.py</code>.</div>
</div>

=== preliminares ===
# Antes de empezar

## Cómo leer este documento

El documento recorre las **52 celdas** del notebook (de la 0 a la 51) **en el mismo orden**. Cada celda aparece igual que en el notebook y justo debajo va su análisis:

- **Celdas Markdown**: se reproducen en un recuadro gris con la etiqueta «Contenido original de la celda».
- **Celdas de código**: se reproducen con numeración de líneas (el análisis cita esos números). Debajo van sus **salidas** (texto, tablas, figuras y avisos de `stderr`), con una franja azul a la izquierda.
- **Análisis**: tras la línea verde «Análisis de la celda N» empieza el comentario de este documento: qué hace la celda, cómo se lee la salida, por qué se tomó cada decisión y qué opinamos.
- Las celdas 7, 9 y 19 del notebook son solo un enlace al código que se ejecuta (`twap_env.py`, `twap_agents.py` y `ej2.py`). Como sin ese código no se entiende el notebook, en esas tres celdas el análisis incluye el **código fuente completo**, comentado por bloques (recuadros morados, con la numeración real del fichero). Es lo único que aparece aquí y no está escrito literalmente en el notebook.

Dentro de los análisis hay cinco tipos de recuadro:

<div class="legend">
<div class="box clave">

<span class="lbl">Idea clave</span>
Lo que hay que llevarse de la celda. Útil para repasar o para la exposición.

</div>
<div class="box mates">

<span class="lbl">Razonamiento / cálculo</span>
Derivaciones y comprobaciones numéricas que justifican lo que se ve en las salidas.

</div>
<div class="box ojo">

<span class="lbl">Ojo</span>
Discrepancias entre el texto y las salidas, sutilezas del código o trampas de interpretación.

</div>
<div class="box opinion">

<span class="lbl">Opinión</span>
Valoración crítica: qué está bien resuelto, qué es discutible y qué se podría mejorar.

</div>
<div class="box pregunta">

<span class="lbl">Posible pregunta</span>
Preguntas que podría hacer el profesor en la exposición, con una respuesta corta.

</div>
</div>

Convenciones: en el texto se usa la coma decimal, como en el notebook. Las salidas se reproducen tal cual, con punto decimal. «pb» son puntos básicos (0,01 %) y «pp», puntos porcentuales **de la orden** (no de precio).

<div class="box ojo">

<span class="lbl">Ojo · algunas cifras del texto son de una ejecución anterior</span>
El historial de git muestra que los textos de «Lectura» se escribieron sobre una ejecución anterior del notebook (commit `0ce110a`: el agente quedaba a 0,535 pp del plan y se guardaron sus pesos en `ej2_ddqn.weights.h5`). En el commit consolidado (`c464152`) el notebook se volvió a ejecutar y el agente obtuvo 0,544 pp, pero algunos textos conservan cifras antiguas (frontera +0,008, correlación 0,994, diferencia de 0,014 pp…). Las **salidas son las que mandan**. Cada caso se señala en su celda y la sección final «Revisión crítica» los resume todos. Ninguno cambia las conclusiones.

</div>

## El problema en cinco minutos

### La tarea de ejecución

Un cliente entrega al bróker una **orden CARE de compra**: «compra V títulos de Repsol en los próximos N intervalos de 5 segundos y hazlo lo mejor que puedas». En la práctica:

- **N** está entre 400 y 600 steps (entre 33 y 50 minutos) y **V** entre el 7,5 % y el 12,5 % de N (de 30 a 75 títulos).
- La orden se trocea en **órdenes hijas de 1 título**, siempre **agresivas**: se compran al mejor precio vendedor (`ask1`) y se ejecutan al instante. No hay impacto de mercado ni costes de transacción.
- El agente solo decide **cuándo** comprar: en cada step, **esperar (0)** o **comprar 1 título (1)**.

El benchmark financiero es el **VWAP** del mercado durante el episodio (precio medio ponderado por volumen). El **slippage** mide cuánto más caro ha comprado el algoritmo que ese VWAP:

<div class="eq">slippage (pb) = 10.000 × (precio medio pagado / VWAP − 1)</div>

En una compra, un slippage **positivo es malo** (se ha pagado más que el mercado).

### Qué es un TWAP

Un **TWAP** (*time-weighted average price*) reparte la orden **uniformemente en el tiempo**: V/N títulos por step. Con hijas de 1 título, eso es **una compra cada N/V steps** (entre 8 y 13). Es el algoritmo más sencillo y predecible. Los clientes confían en él porque no concentra la orden en ningún momento. La regla que da el enunciado, con el estado (τ, ν) = (tiempo restante, volumen restante) en fracción, es:

<div class="eq">comprar si ν &gt; τ  (queda más fracción de orden que de tiempo)</div>

Un TWAP no es un VWAP: el VWAP pondera por el volumen del mercado, que se concentra en ciertos momentos. Un TWAP compra igual en todos los momentos, así que su precio medio se aparta del VWAP cuando el volumen está concentrado. La figura del enunciado (celda 4) lo muestra bien.

### El ejercicio 1 en una página

El ejercicio 2 parte del agente del ejercicio 1 y cambia solo la recompensa. Conviene recordar cómo era:

| Pieza | Ejercicio 1 |
|---|---|
| Estado | (τ, ν): tiempo restante y volumen restante, en fracción |
| Acciones | 0 = esperar, 1 = comprar 1 título al `ask1` |
| Recompensa por compra | (VWAP del episodio − precio) / VWAP × 10⁴ × 1/V: el coste de esa compra frente al VWAP, en pb y escalado para que el retorno del episodio sea −slippage |
| Recompensa terminal | si se acaba el tiempo con títulos pendientes: compra forzada al último `ask` + 50 pb × fracción pendiente |
| Agente | Double DQN, 2 capas de 64 neuronas, γ = 0,999, compra forzada en el primer step |
| Resultado | El agente **espera y compra casi todo al final**: decide por el reloj, no por el plan (celda 36) |

El agente del ejercicio 1 no aprende un TWAP porque su recompensa no le da ninguna razón para repartir la orden. El ejercicio 2 corrige justo eso.

<div class="box ojo">

<span class="lbl">Ojo · de qué «ejercicio 1» se habla</span>
El ejercicio 1 tiene dos notebooks: el principal, `ej1_execution_lab.ipynb`, y el desarrollo técnico, `ej1_desarrollo_tecnico.ipynb`. El ejercicio 2 hereda de los **módulos de `src/` del desarrollo técnico**, y la tabla de arriba describe a ese agente ajustado (γ = 0,999, pesos `ej1_ddqn.weights.h5`), que **espera y compra al final**. El DDQN básico de la primera pasada del notebook principal hace lo contrario: compra al principio. Ninguno de los dos reparte la orden.

</div>

## Lo mínimo de RL para seguir el notebook

### Elementos

- **Estado s, acción a, recompensa r, estado siguiente s′.** El agente interactúa step a step con el entorno (`env.step(a)` devuelve `s′, r, done, info`).
- **Valor Q(s, a)**: la suma descontada de recompensas que se espera obtener si en s se toma a y después se actúa bien: Q(s, a) = E[r₀ + γ·r₁ + γ²·r₂ + …].
- **Ecuación de Bellman**: Q(s, a) = r + γ·max<sub>a′</sub> Q(s′, a′). Si el episodio termina, Q(s, a) = r.
- **Política greedy**: elegir la acción de mayor Q. Es la que se evalúa «sin exploración» (ε = 0).

### DQN y Double DQN (el agente del notebook)

- Una **red neuronal** (2 capas densas de 64 neuronas con ReLU y una salida lineal con 2 valores: Q(s, esperar) y Q(s, comprar)) aproxima Q.
- Se entrena con **MSE** contra un objetivo calculado con Bellman. En **Double DQN**, la red principal **elige** la mejor acción del estado siguiente y una **red objetivo** (copia congelada que se refresca cada 80 steps) la **valora**: y = r + γ·Q<sub>obj</sub>(s′, argmax<sub>a′</sub> Q<sub>princ</sub>(s′, a′)). Separar elegir y valorar reduce la sobreestimación de Q.
- **Replay buffer**: cola FIFO (`deque`) con las experiencias (s, a, r, s′). Se entrena con lotes muestreados al azar, lo que rompe la correlación entre steps consecutivos. Con *combined experience replay* (CER), cada lote de 32 lleva 31 experiencias al azar más la última.
- **ε-greedy**: con probabilidad ε se explora y con 1 − ε se actúa de forma greedy. Aquí la exploración no es una moneda al 50 %: se compra con probabilidad p = títulos pendientes / steps restantes, el ritmo justo para acabar a tiempo.

### γ y el horizonte

γ fija cuánto pesa el futuro. Dos reglas prácticas que usa el notebook:

- **Horizonte efectivo** ≈ 1 / (1 − γ) steps: con γ = 0,5, unos 2 steps; con 0,9, 10; con 0,999, 1.000.
- **Escala de Q** ≈ recompensa típica / (1 − γ): con recompensas de −0,5 por step, Q ≈ −1 con γ = 0,5 y Q ≈ −500 con γ = 0,999.

### *terminated* frente a *truncated*

Un episodio puede acabar porque se completa la orden (**terminated**, final natural) o porque se agota el tiempo (**truncated**). Si el corte por tiempo fuera artificial (el reloj no está en el estado), lo correcto sería seguir haciendo *bootstrapping* desde s′. Aquí τ sí está en el estado, así que el final en t = N es parte real del problema y los dos finales se pueden tratar como terminales. Se vuelve sobre esto en la celda 6.

## Notación del ejercicio 2

| Símbolo | Significado | Rango o ejemplo |
|---|---|---|
| N | steps del episodio (bins de 5 s) | 400–600 |
| V | títulos de la orden | 30–75 |
| ρ = V/N | ritmo del plan, títulos por step | 0,075–0,125 |
| t | steps transcurridos | 0 … N |
| x | títulos comprados | 0 … V |
| ρ·t | lo que llevaría comprado un TWAP continuo | |
| d = x − ρ·t | desviación respecto al plan en **títulos** (d &gt; 0: adelantado) | |
| e = 100·d/V | la misma desviación en **pp de la orden** | |
| τ = (N − t)/N, ν = (V − x)/V | estado: tiempo y volumen restantes | [0, 1] |

<div class="box mates">

<span class="lbl">Razonamiento · por qué e = 100·(τ − ν)</span>
τ − ν = (1 − t/N) − (1 − x/V) = x/V − t/N = (x − ρ·t)/V = d/V. Por tanto, **e = 100·d/V = 100·(τ − ν)**. Consecuencias:

- La diagonal ν = τ del plano del estado es exactamente «ir según el plan».
- La regla del TWAP «compra si ν &gt; τ» equivale a «compra si e &lt; 0», es decir, si vas retrasado.
- La recompensa −|e| es **función del estado** (τ, ν). En títulos (−|d| = −V·|τ − ν|) no lo sería, porque V no está en el estado. Es uno de los argumentos de la celda 5.

</div>

## Mapa del código

<div class="map">
<div><b>Notebook</b><code>ejercicios/ej2_twap.ipynb</code> orquesta todo: pruebas, entrenamiento final, gráficos y lectura de los experimentos.</div>
<div><b>Entrenamiento</b><code>src/training/ej2.py</code>: <code>BASE</code>, <code>make_env</code>, <code>make_agent</code>, <code>greedy_eval</code>, <code>train_with_eval</code> y los experimentos (<code>--exp gamma|buffer|tail</code>).</div>
<div><b>Bucles del ejercicio 1</b><code>src/training/ej1.py</code>: <code>set_seeds</code>, <code>fill_buffer</code>, <code>train</code>, <code>evaluate</code> (los del taller).</div>
<div><b>Entorno</b><code>TwapEnv</code> (<code>src/envs/twap_env.py</code>) hereda de <code>BestExecutionEnv</code> (<code>src/envs/best_execution_env.py</code>) y solo cambia la recompensa y las métricas.</div>
<div><b>Agentes</b><code>TwapDDQNAgent</code> → <code>FastDDQNAgent</code> → <code>DDQNAgent</code> (taller). <code>RoundTWAP</code> → <code>TWAP</code>. <code>RandomAgent</code> → <code>TWAP</code>.</div>
<div><b>Resultados</b><code>ejercicios/resultados/</code>: CSV de γ, buffer y cola; pesos del ejercicio 1 y del ejercicio 2; carpeta <code>ej2/</code> con la variante diferencial (apéndice).</div>
</div>

## Las cifras que conviene recordar

| Qué | Valor | Dónde |
|---|---|---|
| Distancia media al plan del DDQN del ejercicio 2 | 0,544 pp (0,259 títulos) | celda 25 |
| Óptimo teórico (TWAP de redondeo) | 0,521 pp (0,250 títulos) | celda 11 |
| TWAP del enunciado | 0,852 pp (0,408 títulos) | celda 11 |
| DDQN del ejercicio 1 (misma red y estado) | 27,9 pp (13,8 títulos) | celda 25 |
| Órdenes completadas por el DDQN | 150 de 150 | celda 25 |
| Regularidad de las compras (CV de la separación) | 0,041 (TWAP: 0,040) | celda 25 |
| Correlación del slippage con el TWAP | 0,995 | celda 39 |
| Frontera aprendida | ν − τ = +0,0070 (paralela a la diagonal) | celda 36 |
| Cuándo aprende la política | hacia el episodio 100–120 de 300 | celda 21 |
| Hiperparámetros elegidos | γ = 0,5; buffer 50.000; 300 episodios | celdas 42–47 |
