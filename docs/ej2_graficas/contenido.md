<div class="head">
<div class="kicker">MIAX · Taller de RL aplicado a ejecución · Ejercicio 2</div>
<div class="title">Un TWAP aprendido con RL: gráficas, cifras e interpretación</div>
<div class="sub">Qué muestra cada figura y cada tabla del notebook <code>ejercicios/ej2_twap.ipynb</code>, de dónde sale cada número y qué conclusión sostiene.</div>
<div class="kpis">
<div><b>0,535 pp</b>error medio del agente frente al plan (0,257 títulos)</div>
<div class="good"><b>0,521 pp</b>óptimo de la recompensa (TWAP de redondeo)</div>
<div class="ref"><b>0,852 pp</b>TWAP del enunciado</div>
<div class="good"><b>150 / 150</b>órdenes completadas sin compra forzada</div>
<div><b>0,994</b>correlación del slippage con el del TWAP</div>
</div>
</div>

**Cómo leer este documento.** Está ordenado por temas, no por celdas. Todas las cifras salen de las salidas del notebook con los pesos publicados (`ej2_ddqn.weights.h5`) y de los CSV de `ejercicios/resultados/`. Se evalúa siempre en los **mismos 150 episodios** (semillas 777 a 926): órdenes de Repsol con días, horas, duraciones N y tamaños V distintos. Bajo cada figura se indica la celda que la genera. Para el código, está el otro PDF: `docs/ejercicio_2_notebook_explicado.pdf`.

@@indice

<div class="box clave">

<span class="lbl">El ejercicio 2 en cinco ideas</span>

1. **La recompensa decide el comportamiento.** En el ejercicio 1 se premia comprar barato frente al VWAP. Como el precio no tiene tendencia, no hay ninguna razón para repartir la orden, y el agente espera y compra al final. Aquí se premia **ir pegado al plan**: r = −|e|, la distancia al calendario del TWAP en puntos porcentuales (pp) de la orden.
2. **Se comprueba antes de entrenar.** Con esta recompensa, la mejor política posible es un TWAP (el TWAP de redondeo, 0,521 pp), y el problema deja de depender del mercado.
3. **El agente lo aprende.** Llega a 0,535 pp: a 0,014 pp del óptimo y muy por debajo del TWAP del enunciado. Completa todas las órdenes. Su mapa de decisión es la diagonal ν = τ, que es la regla del TWAP, y nadie se la ha programado.
4. **Cuesta lo mismo que un TWAP.** Su slippage coincide episodio a episodio con el del TWAP del enunciado. Replicar un benchmark no lo mejora.
5. **Los hiperparámetros dependen de la recompensa.** γ = 0,5, cuando en el ejercicio 1 era 0,999: con γ ≥ 0,95 el aprendizaje se rompe. Además, un buffer de unas 100 partidas y una recompensa de cola para que terminar antes no sea un premio.

</div>

# 1. El problema y la recompensa

## 1.1 Qué se pide y qué se cambia

El enunciado pide que el agente del ejercicio 1 se comporte como un **TWAP**: repartir la orden de forma uniforme en el tiempo, llegando ahí **mediante la recompensa** y sin programar la regla. Se conservan el estado (τ, ν), con el tiempo y el volumen restantes en fracción, las acciones (esperar o comprar 1 título al `ask`), la red (Double DQN, 2 × 64) y los bucles del ejercicio 1. **Solo cambia la recompensa**, y por eso la comparación entre los dos agentes demuestra que la causa del cambio es la recompensa.

<div class="side flow">

@@fig 4 44 | Gráfico de referencia del enunciado. Abajo, el volumen acumulado del algoritmo (naranja) sube en escalones regulares pegado a una recta, mientras el del mercado (azul) es irregular. Es el comportamiento objetivo.

<div>

**Notación.** Una orden tiene **V** títulos (30–75) y dura **N** steps de 5 s (400–600). El plan continuo lleva comprado ρ·t títulos en el step t, con un ritmo **ρ = V/N** (una compra cada 8–13 steps). Si se llevan x títulos:

<div class="eq">d = x − ρ·t (títulos)&emsp;&emsp;e = 100·d/V = 100·(τ − ν) (pp)</div>

d &gt; 0 es ir adelantado. **Ir sobre la diagonal ν = τ es ir según el plan**, y la regla del TWAP del enunciado («compra si ν &gt; τ») es «compra si vas retrasado».

**Recompensa:** r = −|e|, medida **después** de la acción, en cada step. Cuando la orden se completa antes de tiempo, se añade una **recompensa de cola** con lo que habría costado el diente de sierra hasta el final (sección 6.3).

</div>
</div>

## 1.2 Por qué esta forma de medir la distancia

<table>
<thead><tr><th>Decisión</th><th>Alternativa descartada</th><th>Motivo</th></tr></thead>
<tbody>
<tr><td>Distancia al plan</td><td>Coste frente al VWAP (ej. 1)</td><td>El coste no dice <i>cuándo</i> comprar. Sin tendencia, todas las fechas cuestan lo mismo y el desempate lo pone γ &lt; 1, que favorece aplazar.</td></tr>
<tr><td>En pp de la orden</td><td>En títulos, −|d|</td><td>Daba el mismo comportamiento, pero |e| = 100·|τ − ν| es función del estado que ve la red, vale para cualquier orden y se puede sumar al slippage en pb en el ejercicio 4.</td></tr>
<tr><td>Valor absoluto, sin banda</td><td>Recompensa «diferencial» (comparar con la mejor acción)</td><td>La diferencial lleva la regla del TWAP dentro y no crece con la distancia: esperar 10 títulos por detrás cuesta −1,01, casi lo mismo que 1 título por detrás (−1,00). −|e| cuesta −20 pp frente a −2 pp. Se compara en el apéndice.</td></tr>
</tbody>
</table>

<div class="box mates">

<span class="lbl">Consecuencia · el problema deja de depender del mercado</span>
τ baja 1/N en cada step y ν baja 1/V si se compra. La recompensa solo depende de e = 100·(τ − ν). **Ningún precio ni volumen interviene**, así que el día y la hora no pueden influir en el aprendizaje. El requisito de funcionar con distintos días y horas se cumple por construcción. Lo que hay que generalizar de verdad son **distintas N y V**.

</div>

# 2. Antes de entrenar: ¿la recompensa apunta al TWAP?

## 2.1 Tres políticas fijas con la nueva recompensa

<table>
<thead><tr><th>Política</th><th class="n">Retorno</th><th class="n">|e| medio (pp)</th><th class="n">|e| máx (pp)</th><th class="n">|d| medio (títulos)</th><th class="n">% completas</th><th class="n">% tiempo</th><th class="n">CV separación</th><th class="n">Slippage (pb)</th></tr></thead>
<tbody>
<tr class="ok"><td>TWAP de redondeo</td><td class="n">−254,7</td><td class="n"><b>0,521</b></td><td class="n">1,467</td><td class="n">0,250</td><td class="n">100</td><td class="n">99,0</td><td class="n">0,040</td><td class="n">2,27</td></tr>
<tr><td>TWAP del enunciado</td><td class="n">−413,2</td><td class="n">0,852</td><td class="n">2,695</td><td class="n">0,408</td><td class="n">100</td><td class="n">98,2</td><td class="n">0,040</td><td class="n">2,29</td></tr>
<tr><td>Aleatorio</td><td class="n">−2.161,1</td><td class="n">4,419</td><td class="n">23,100</td><td class="n">2,139</td><td class="n">100</td><td class="n">98,2</td><td class="n">0,944</td><td class="n">2,06</td></tr>
</tbody>
</table>
<p class="small">Medias sobre los 150 episodios. «|e| máx» es el del peor episodio. «CV separación» es el coeficiente de variación de los steps entre compras: cuanto menor, más regular. El TWAP de redondeo compra cuando, tras esperar, el retraso superaría medio título. El «aleatorio» es la exploración del ejercicio 1, que compra con probabilidad p = pendientes / steps restantes.</p>

<div class="read">
<div><b>El óptimo es un TWAP</b>El TWAP de redondeo tiene el mejor retorno y el menor error. Con −|e|, la mejor política posible reparte la orden de forma uniforme: la recompensa apunta donde se quiere.</div>
<div><b>Los dos TWAP compran igual de regular</b>Mismo CV (0,040) y mismo slippage. Solo se diferencian en que el del enunciado va siempre medio título por delante. Por eso el agente se parecerá más al de redondeo.</div>
<div><b>Retorno ≈ −N × |e| medio</b>−254,7 ≈ −0,521 × ~490 steps. El retorno depende de N, y |e| medio es su versión comparable entre órdenes. Por eso las tablas usan |e|.</div>
<div><b>El aleatorio completa el 100 %</b>Con p = pendientes / steps restantes, en cuanto quedan tantos títulos como steps, p = 1. Siempre termina, pero lejos del plan (4,4 pp) y a ráfagas (CV 0,94).</div>
</div>

<div class="box mates">

<span class="lbl">La fórmula del diente de sierra · de dónde salen 0,250 y 0,408 títulos</span>
Comprando de 1 en 1, d sube 1 al comprar y baja ρ en cada step: recorre una y otra vez un intervalo de anchura 1. Si ese intervalo está centrado en c, el error medio es

<div class="eq">E|d| = 1/4 + c² títulos&emsp;(para |c| ≤ 1/2)</div>

- **Redondeo:** d ∈ [−0,5; 0,5], c = 0 → **0,25 títulos**, el mínimo posible comprando de 1 en 1. En pp es 25/V: de 0,83 pp con V = 30 a 0,33 pp con V = 75.
- **TWAP del enunciado:** d ∈ [−ρ; 1 − ρ), c = 0,5 − ρ ≈ 0,4 → 0,25 + 0,16 = **0,41 títulos**.

Toda la diferencia entre los dos TWAP es ese desplazamiento de medio título. Ninguno de los dos compra peor que el otro.

</div>

## 2.2 La recompensa no mira el mercado, y la exploración sale de la diagonal

**Prueba de independencia del mercado.** Se juega el mismo episodio con el TWAP de redondeo dos veces. En la segunda, los precios del libro se sustituyen por el doble más ruido. Resultado: `steps: 493 | recompensas idénticas con otros precios: True`. Las 493 recompensas coinciden. Es la evidencia de que el día y la hora no influyen.

<div class="side">

@@fig 16 52 | Desviación d (títulos) que visita la exploración adaptativa en 40 episodios. Las líneas verdes marcan ±0,5 títulos, la zona por la que se mueve el TWAP óptimo.

<div>

**Lectura.** El 90 % central de los steps está entre **−4,3 y +4,4 títulos**, y el **84 %** cae fuera de la franja del óptimo. La exploración se corrige sola (si va retrasada, p sube), así que queda centrada en el plan. Aun así, se aleja varios títulos a los dos lados.

**Por qué importa.** La red solo da valores Q fiables donde ha visto datos. Si la exploración no saliera de la diagonal, el agente no sabría volver cuando se desviara. Con esta cobertura puede aprender a volver, y no hizo falta ampliar la exploración.

**Lo que no muestra:** cómo de cubierto está cada punto del plano (τ, ν). El final del episodio (τ → 0 con ν pequeño) se visita poco, y por eso el agente tarda en aprender a comprar el último título (sección 3).

</div>
</div>

# 3. Entrenamiento

Configuración del agente final: γ = 0,5, buffer de 50.000 experiencias (unas 100 partidas), recompensa de cola, 300 episodios, ε lineal de 1 a 0,05 en 150 episodios, buffer inicial de 12.500 steps aleatorios, una actualización cada 8 steps y red objetivo refrescada cada 80. Cada 20 episodios se evalúa sin exploración en 20 episodios fijos.

<table>
<thead><tr><th>Episodio</th><th class="n">20</th><th class="n">40</th><th class="n">60</th><th class="n">80</th><th class="n">100</th><th class="n">120</th><th class="n">140</th><th class="n">160</th><th class="n">180</th><th class="n">200</th><th class="n">220–300</th></tr></thead>
<tbody>
<tr><td>ε</td><td class="n">0,87</td><td class="n">0,75</td><td class="n">0,62</td><td class="n">0,49</td><td class="n">0,37</td><td class="n">0,24</td><td class="n">0,11</td><td class="n">0,05</td><td class="n">0,05</td><td class="n">0,05</td><td class="n">0,05</td></tr>
<tr class="hl"><td>|e| medio (pp)</td><td class="n">50,10</td><td class="n">50,10</td><td class="n">3,37</td><td class="n">1,10</td><td class="n">0,56</td><td class="n">0,55</td><td class="n">0,55</td><td class="n">0,68</td><td class="n">0,60</td><td class="n">0,55</td><td class="n">0,54–0,57</td></tr>
<tr><td>% completas</td><td class="n">0</td><td class="n">0</td><td class="n">0</td><td class="n">0</td><td class="n">90</td><td class="n">100</td><td class="n">100</td><td class="n">80</td><td class="n">100</td><td class="n">100</td><td class="n">100</td></tr>
</tbody>
</table>

@@fig 22 100 | Izquierda: retorno de cada episodio de entrenamiento (gris), su media móvil de 20 (azul) y ε (punteado), en escala symlog. Derecha: |e| medio sin exploración en cada evaluación, en escala logarítmica, con el óptimo (0,521, verde) y el TWAP del enunciado (0,852, negro).

<div class="read">
<div><b>50,10 pp = «no comprar nunca»</b>Sin compras, e<sub>k</sub> = −100·k/N, y su media es 100·(N + 1)/(2N) ≈ 50,1 pp. Al principio la red apenas distingue entre las dos acciones y el argmax sale «esperar». Volverá a aparecer con γ alto.</div>
<div><b>Aprendido hacia el episodio 100</b>En el 60 ya sigue el plan a grandes rasgos (3,4 pp) y en el 100 está en el óptimo, con ε todavía en 0,37. La mitad final del periodo de exploración casi no aporta: es la motivación del ejercicio 3.</div>
<div><b>«0 % completas» con 1,1 pp</b>Basta con que falte un título al final para que la orden cuente como incompleta. El tramo final está poco explorado y es lo último que se aprende. Lo mismo explica el 90 % del episodio 100.</div>
<div><b>Un bache y nada más</b>En el episodio 160 deja el último título sin comprar en 4 de las 20 órdenes (0,68 pp). Se recupera, y desde el 200 queda estable entre 0,54 y 0,57 pp. Los pesos publicados son los del episodio 300.</div>
</div>

<div class="box ojo">

<span class="lbl">Ojo · qué gráfico enseñar</span>
El panel izquierdo mezcla aprendizaje y exploración: el retorno sube también porque ε baja. **El panel derecho es el que cuenta cuándo se aprende.** Un reentreno en otra máquina dio un agente de 0,544 pp en vez de 0,535. La diferencia, 0,009 pp, es menor que la variación entre semillas (0,016 pp). Por eso el notebook carga los pesos publicados salvo que se active `REENTRENAR`.

</div>

# 4. Resultados: ¿se comporta como un TWAP?

## 4.1 La tabla principal

<table>
<thead><tr><th>Política</th><th class="n">|e| medio (pp)</th><th class="n">|e| máx (pp)</th><th class="n">|d| medio (títulos)</th><th class="n">% completas</th><th class="n">% tiempo</th><th class="n">CV separación</th><th class="n">Slippage (pb)</th></tr></thead>
<tbody>
<tr class="hl"><td>DDQN ejercicio 2</td><td class="n">0,535</td><td class="n">1,943</td><td class="n">0,257</td><td class="n">100</td><td class="n">99,0</td><td class="n">0,041</td><td class="n">2,28</td></tr>
<tr class="ok"><td>TWAP de redondeo (óptimo)</td><td class="n">0,521</td><td class="n">1,467</td><td class="n">0,250</td><td class="n">100</td><td class="n">99,0</td><td class="n">0,040</td><td class="n">2,27</td></tr>
<tr><td>TWAP del enunciado</td><td class="n">0,852</td><td class="n">2,695</td><td class="n">0,408</td><td class="n">100</td><td class="n">98,2</td><td class="n">0,040</td><td class="n">2,29</td></tr>
<tr><td>DDQN ejercicio 1 (recompensa de precio)</td><td class="n">27,913</td><td class="n">64,354</td><td class="n">13,844</td><td class="n">100</td><td class="n">81,3</td><td class="n">5,548</td><td class="n">2,38</td></tr>
<tr><td>Aleatorio</td><td class="n">4,419</td><td class="n">23,100</td><td class="n">2,139</td><td class="n">100</td><td class="n">98,2</td><td class="n">0,944</td><td class="n">2,06</td></tr>
</tbody>
</table>

<div class="read">
<div><b>A 0,014 pp del óptimo</b>0,535 frente a 0,521 pp: 0,257 títulos de error medio, casi en el suelo de 0,25 que impone comprar de 1 en 1. Va 0,32 pp por debajo del TWAP del enunciado.</div>
<div><b>Un TWAP por regularidad y por final</b>CV 0,041, como los dos TWAP. Termina en el 99,0 % del plazo, como el redondeo, y completa las 150 órdenes sin compra forzada.</div>
<div><b>El agente del ejercicio 1, con la misma red</b>Se aleja 27,9 pp de media (64 pp en el peor momento), compra a ráfagas (CV 5,5) y acaba en el 81 % del plazo. Es el agente ajustado del ejercicio 1 (γ = 0,999), que espera y compra al final.</div>
<div><b>El dato financiero del ejercicio 1</b>Se entrenó para comprar barato y paga 2,38 pb, más que cualquier TWAP. Con solo (τ, ν) no puede predecir el precio: lo único que aprendió fue a aplazar.</div>
</div>

## 4.2 Un episodio en el formato del enunciado

<div class="side">

@@fig 28 56 | Episodio 0 de la evaluación (2018-02-23, 16:01, N = 503, V = 53). Arriba, el *mid* (rojo), el VWAP del mercado (azul) y el precio medio del agente (naranja). Abajo, los volúmenes acumulados del mercado y del agente.

<div>

**Abajo, lo que se pedía:** el volumen acumulado del agente es una **escalera recta** de 0 a 1, con compras equiespaciadas (una cada ~9,5 steps) hasta el final. Es la misma forma que la referencia del enunciado. El mercado, en cambio, negocia a tirones.

**Arriba, el coste de ese episodio:** el precio medio del agente queda por encima del VWAP todo el rato y acaba en unos **+4 pb**. Hay dos causas, y ninguna es un fallo. Se compra al `ask` frente a un VWAP a *mid* (medio spread en cada compra). Además, el mercado negoció más durante y después de la caída del precio, mientras que un TWAP compra lo mismo en cada momento, también al principio, cuando el precio estaba alto.

**Matiz para la exposición:** un episodio es la ilustración, no la prueba. La prueba es la tabla de 150 episodios y las figuras siguientes.

</div>
</div>

## 4.3 Distintas duraciones y tamaños

@@fig 30 100 | Volumen acumulado (% de la orden) en los cuatro episodios más extremos de la evaluación: DDQN (azul) frente al TWAP del enunciado (negro punteado) y el plan continuo.

<table>
<thead><tr><th>Panel</th><th>Día y hora</th><th class="n">N</th><th class="n">V</th><th class="n">ρ</th><th>Una compra cada</th></tr></thead>
<tbody>
<tr><td>corta · lenta</td><td>2018-02-23 15:15</td><td class="n">405</td><td class="n">34</td><td class="n">0,084</td><td>~12 steps</td></tr>
<tr><td>corta · rápida</td><td>2018-02-07 13:40</td><td class="n">403</td><td class="n">48</td><td class="n">0,119</td><td>~8,4 steps</td></tr>
<tr><td>larga · lenta</td><td>2018-01-29 15:15</td><td class="n">596</td><td class="n">46</td><td class="n">0,077</td><td>~13 steps</td></tr>
<tr><td>larga · rápida</td><td>2018-01-10 14:57</td><td class="n">590</td><td class="n">71</td><td class="n">0,120</td><td>~8,3 steps</td></tr>
</tbody>
</table>

En los cuatro casos el DDQN es una escalera pegada a la diagonal de principio a fin, y se superpone al TWAP del enunciado: **el ritmo es el correcto** en órdenes muy distintas. A esta escala no se ve medio título de diferencia (un 0,7–1,5 % de la orden). Para eso está el zoom.

## 4.4 De cerca: el diente de sierra

@@fig 32 82 | Desviación d (títulos) en los primeros 80 steps del episodio «corta · rápida» (N = 403, V = 48, ρ = 0,119). En la leyenda, el |d| medio de cada política en todo el episodio.

<div class="pair">

<div>

| Política | Oscila entre | Centro c | \|d\| medio |
|---|---|---|---|
| TWAP del enunciado | −0,12 y +0,88 | +0,38 | 0,39 |
| TWAP de redondeo | −0,48 y +0,52 | ≈ 0 | 0,25 |
| DDQN | −0,53 y +0,45 | ≈ −0,02 | 0,25 |

</div>

<div>

Las tres curvas bajan con la misma pendiente (−ρ por step) y solo se separan, exactamente 1 título, en los steps en que una ya ha comprado y otra todavía no. El DDQN hace **el mismo diente de sierra que el óptimo**: deja que el retraso crezca hasta casi medio título, compra y vuelve a empezar. La fórmula lo confirma para el TWAP del enunciado: 1/4 + (0,5 − 0,119)² = 0,395 ≈ 0,39.

</div>
</div>

## 4.5 ¿Depende el error de la duración, el tamaño o la hora?

@@fig 34 100 | |e| medio por episodio frente a la duración N, el tamaño V y la hora de inicio: TWAP del enunciado (negro), óptimo (verde) y DDQN (azul).

<div class="read">
<div><b>Frente a N y frente a la hora: nada</b>No hay tendencia con la duración (la dispersión vertical viene de V) ni ningún patrón entre las 13:00 y las 16:50. Es lo esperado: la recompensa no mira el mercado.</div>
<div><b>Frente a V: tres curvas casi exactas</b>El error depende casi solo del tamaño: TWAP del enunciado ≈ 41/V pp, óptimo ≈ 25/V pp. El DDQN coincide con el óptimo en las órdenes medianas (V ≈ 40–55) y queda algo por encima en los extremos.</div>
</div>

<div class="box mates">

<span class="lbl">Por qué el DDQN se separa en los dos extremos</span>
El agente usa una frontera casi fija: compra si ν − τ &gt; 0,0084 (sección 4.6), es decir, si va retrasado más de 0,0084·V títulos. El óptimo compra cuando el retraso supera 0,5 − ρ. El centro de su diente de sierra queda desplazado c = 0,5 − ρ − 0,0084·V, y su error es 100·(1/4 + c²)/V pp.

| Orden | c (títulos) | DDQN (pp) | Óptimo (pp) |
|---|---|---|---|
| V = 34, ρ = 0,084 | +0,13 | 0,79 | 0,74 |
| V = 48, ρ = 0,10 | ≈ 0 | ≈ 0,52 | ≈ 0,52 |
| V = 71, ρ = 0,12 | −0,22 | 0,42 | 0,35 |

Una frontera única solo es exacta para un tamaño, V ≈ 48 títulos. En las órdenes pequeñas compra un poco antes de lo óptimo y en las grandes un poco después. Los valores calculados coinciden con los de la figura. **La causa es que V no está en el estado.**

</div>

## 4.6 Qué ha aprendido: el mapa de la política

@@fig 36 88 | Acción elegida en cada punto del estado (τ, ν): azul = comprar, crema = esperar. El tiempo avanza hacia la derecha (τ va de 1 a 0). La diagonal discontinua es el plan.

<div class="read">
<div><b>Ejercicio 1: frontera vertical</b>Decide por el reloj: espera hasta que queda ~30 % del tiempo y entonces compra siempre, incluso yendo adelantado. La diagonal no influye.</div>
<div><b>Ejercicio 2: frontera en la diagonal</b>Compra por encima (retrasado) y espera por debajo (adelantado). Es exactamente la regla del TWAP, aprendida solo a partir de −|e|. Es la figura central de la exposición.</div>
</div>

**Medida de la frontera.** Para 91 valores de τ se busca el primer ν en que compra: `frontera aprendida − diagonal: media +0,0084, rango [+0,0075, +0,0090]`. Es una recta **paralela a la diagonal**, desplazada un 0,84 % de la orden. La frontera exacta del redondeo es ν − τ &gt; 0,5/V − 1/N (el −1/N es el desfase de medir la recompensa tras actuar). Va de ≈ 0,005 (V = 75) a ≈ 0,014 (V = 30), y 0,0084 cae en medio.

<div class="box mates">

<span class="lbl">Comprobación · el DDQN equivale a «compra si ν − τ &gt; 0,008»</span>
Se ha evaluado en los mismos 150 episodios una regla fija «comprar si ν − τ &gt; f»:

| f | 0 | 0,006 | 0,007 | **0,008** | 0,010 | 0,012 | DDQN | Óptimo (con V y N) |
|---|---|---|---|---|---|---|---|---|
| \|e\| medio (pp) | 0,852 | 0,556 | 0,541 | **0,535** | 0,553 | 0,611 | 0,535 | 0,521 |
| \|e\| máx (pp) | 2,695 | 2,107 | 1,997 | **1,902** | 1,696 | 1,505 | 1,943 | 1,467 |

- Con f = 0 sale exactamente el TWAP del enunciado.
- Con f = 0,008, la mejor frontera única posible, se reproduce al DDQN (0,535 pp y 0,257 títulos los dos). **La red ha aprendido una regla de umbral sobre ν − τ, y en el mejor umbral.**

</div>

<div class="eq">0,535 (DDQN) = 0,521 (óptimo, que conoce V y N) + 0,014 (no ver V ni N) + ≈ 0 (imprecisión del aprendizaje)</div>

<p class="small">Los 0,014 pp son el coste de información del estado (τ, ν): ninguna frontera paralela a la diagonal baja de 0,535. Añadir el tamaño de la orden al estado los recuperaría, pero es una mejora irrelevante para «un comportamiento similar» y queda para el ejercicio 4. El agente de 0,544 pp del reentreno en otra máquina (frontera +0,0070) sí perdía 0,009 pp por aprendizaje.</p>

# 5. La parte financiera: ¿paga lo mismo que el TWAP?

<div class="side">

@@fig 39 34 | Slippage (pb) de cada uno de los 150 episodios: DDQN frente al TWAP del enunciado. La diagonal es «pagan lo mismo».

<div>

`correlación 0,9936 | diferencia media −0,008 pb (IC 95 % ±0,071) | |diferencia| máxima 1,34 pb`

- **Coinciden episodio a episodio** (correlación 0,994). En el peor episodio se separan 1,3 pb.
- **No hay diferencia de coste:** el intervalo [−0,08; +0,06] pb incluye el 0.
- **La dispersión, de −16 a +20 pb, es del mercado, no de la política.** Cuando el precio se mueve y el volumen se concentra en ciertos momentos, el precio de un TWAP se aparta del VWAP en un sentido u otro. Los dos agentes se apartan igual porque compran en casi los mismos instantes.
- **¿Por qué +2,3 pb de media y no 0?** Cualquier política que compre con órdenes agresivas paga medio spread frente a un VWAP valorado a *mid*. Con Repsol (~14 € y tick de 0,005 €), medio tick son ≈ 1,8 pb. Por eso todas las políticas de las tablas pagan entre 2,1 y 2,4 pb.

</div>
</div>

<div class="box clave">

<span class="lbl">Idea clave</span>
Replicar un benchmark no lo mejora: si se compra en los mismos instantes, se paga lo mismo. Bajar el coste exige cambiar el problema (órdenes pasivas, información de mercado en el estado, desviarse del plan a propósito). Es el terreno del ejercicio 4, y por eso importa que la penalización de distancia crezca con lo lejos que se vaya.

</div>

# 6. Hiperparámetros

Cada experimento entrena **3 semillas** por configuración, partiendo de la base (γ = 0,5, buffer de 50.000, con cola) y cambiando un solo parámetro. Las curvas muestran la mediana de las 3 semillas y una banda con el mínimo y el máximo. Las tablas dan el |e| medio de cada semilla, en pp.

## 6.1 El factor de descuento γ

<table>
<thead><tr><th>γ</th><th>|e| por semilla (pp)</th><th class="n">Media</th><th class="n">% completas</th><th>Qué hacen las semillas</th></tr></thead>
<tbody>
<tr class="ok"><td>0</td><td>0,550 · 0,540 · 0,537</td><td class="n">0,542</td><td class="n">100</td><td>Las tres bien</td></tr>
<tr class="hl"><td>0,5 (elegido)</td><td>0,536 · 0,536 · 0,563</td><td class="n">0,545</td><td class="n">100</td><td>Las tres bien</td></tr>
<tr class="ok"><td>0,9</td><td>0,563 · 0,536 · 0,550</td><td class="n">0,550</td><td class="n">100</td><td>Las tres bien, pero aprenden más tarde</td></tr>
<tr><td>0,95</td><td>0,568 · 0,593 · 0,592</td><td class="n">0,584</td><td class="n">69</td><td>Siguen el plan, pero dos dejan títulos para la compra forzada</td></tr>
<tr><td>0,99</td><td>50,10 · 7,36 · 18,48</td><td class="n">25,3</td><td class="n">67</td><td>Una no compra nunca; dos compran a ráfagas (CV 0,4–0,6) y terminan pronto</td></tr>
<tr><td>0,999</td><td>45,01 · 50,10 · 50,10</td><td class="n">48,4</td><td class="n">33</td><td>Dos no compran nunca; una lo compra todo al principio (10 % del plazo)</td></tr>
</tbody>
</table>

@@fig 42 86 | |e| medio sin exploración durante el entrenamiento para cada γ (mediana y banda mínimo–máximo de 3 semillas, escala logarítmica). La línea discontinua es el óptimo.

<div class="read">
<div><b>Aprende peor cuanto mayor es γ</b>γ = 0 y 0,5 llegan al óptimo hacia el episodio 80–120. γ = 0,9 llega hacia el 180–200, con mucha dispersión entre semillas. γ = 0,95 solo se acerca al final. γ = 0,99 y 0,999 se quedan en 20–50 pp: la firma de no comprar.</div>
<div><b>1. La escala de Q entierra la diferencia que decide</b>Q ≈ −|e|/(1 − γ): ≈ −1 con γ = 0,5 y ≈ −500 con γ = 0,999. La diferencia entre comprar y esperar sigue siendo de 0,1–1, y con γ alto queda por debajo del error de ajuste. Es como pesar una pluma pesando un camión con ella y sin ella.</div>
<div><b>2. La información no llega a propagarse</b>Con bootstrapping, la información viaja un step por actualización y la red objetivo se refresca cada 80 steps. Con γ = 0,999 el horizonte (≈ 1.000 steps) es mayor que el episodio.</div>
<div><b>Por qué basta un γ bajo</b>La recompensa es inmediata: el efecto de comprar se ve en el mismo step, y la mejor decisión de cada step es también la mejor para el episodio. En el ejercicio 1 la señal llegaba al final y hacía falta 0,999.</div>
</div>

<p class="small"><b>Por qué 0,5 y no 0.</b> Dan lo mismo dentro del ruido. 0,5 conserva algo de visión hacia delante (una recompensa a 5 steps pesa 0,5⁵ ≈ 3 %), está en el centro de la zona estable (0–0,9) y será útil cuando en el ejercicio 4 entren términos de precio cuyo efecto no es inmediato. <b>Trampas de la tabla del notebook:</b> «% tiempo usado» está en fracción (0,991 = 99,1 %). El CV = 0 de γ = 0,999 no es regularidad perfecta: es una semilla que compra en todos los steps seguidos. Un |e| máx de 100 pp es no haber comprado nada.</p>

## 6.2 El tamaño del buffer

@@fig 44 80 | |e| medio sin exploración para cada tamaño de buffer (mediana y banda de 3 semillas).

<div class="pair">

<div>

| Buffer | \|e\| por semilla (pp) | Media | Desv. |
|---|---|---|---|
| 5.000 (~10 partidas) | 0,561 · 0,536 · 0,650 | 0,583 | 0,060 |
| **50.000 (~100)** | 0,536 · 0,536 · 0,563 | 0,545 | 0,016 |
| 150.000 (~300) | 0,536 · 0,538 · 0,535 | 0,536 | 0,002 |

</div>

<div>

**5.000 olvida:** solo recuerda los últimos ~10 episodios y rebota (hasta 2,3 pp en el episodio 100). **50.000 y 150.000 empatan**: 0,009 pp de diferencia, menos que la desviación entre semillas. 150.000 guarda los 300 episodios enteros.

</div>
</div>

<p class="small"><b>La decisión, con honestidad:</b> en esta versión los datos favorecen ligeramente a 150.000 en todas las columnas, pero es un empate estadístico. Se elige 50.000 porque es la regla de unas 100 partidas, no depende de recordarlo todo (con más episodios, 150.000 también empezaría a olvidar) y porque, en la primera versión, una semilla con 150.000 dejó el 32 % de las órdenes sin completar.</p>

## 6.3 La recompensa de cola

@@fig 46 80 | |e| medio sin exploración con γ = 0,9, con y sin recompensa de cola (mediana y banda de 3 semillas).

<div class="pair">

<div>

| γ | Cola | \|e\| por semilla (pp) | Media |
|---|---|---|---|
| 0,5 | sí | 0,536 · 0,536 · 0,563 | 0,545 |
| 0,5 | no | 0,546 · 0,552 · 0,543 | 0,547 |
| 0,9 | sí | 0,563 · 0,536 · 0,550 | 0,550 |
| 0,9 | no | 0,563 · 0,811 · 0,932 | **0,769** |

</div>

<div>

Con γ = 0,9 sin cola, dos semillas empeoran. La peor termina antes y compra de forma irregular (CV 0,13, 97 % del plazo, picos de 3,8 pp). En la figura, la mediana sin cola se dispara desde el episodio ~200, cuando la política ya completa órdenes y ε está al mínimo.

</div>
</div>

<div class="box mates">

<span class="lbl">Por qué el incentivo a «escapar» crece con γ</span>
Sin cola, completar la orden k steps antes ahorra las penalizaciones de esos k steps. Cerca del final, el diente de sierra cuesta ~0,5 pp por step. Terminar 10 steps antes ahorra, descontado, **≈ 0,5 pp con γ = 0,5** pero **≈ 2,9 pp con γ = 0,9**. Con γ = 0,9 compensa adelantarse y comprar a ráfagas. La cola suma lo que habría costado seguir hasta el final, así que terminar vale lo mismo que seguir y el incentivo desaparece sin coste. Es el experimento más limpio del notebook: hipótesis, predicción de cuándo debe notarse y confirmación.

</div>

# 7. Apéndice: la recompensa diferencial

La otra versión del grupo (PR #3) entrena con una señal local: tras cada acción, el error en títulos menos el menor error alcanzable comprando o esperando, más un término pequeño de distancia (0,05·e/V). Un piloto en una sola orden la completó con 0,634 pp tras 24 episodios. En órdenes variables se eligió γ = 0,9 y buffer de 24.000, y se guardaron los pesos del episodio 48 (presupuesto de 72 episodios).

@@fig 50 86 | Primera orden del panel (2018-02-23, 16:01, N = 503, V = 53): las dos políticas frente al plan, en todo el plazo y en detalle al inicio.

<div class="pair">

<div>

| Política | Completas | MAE medio | Peor MAE |
|---|---|---|---|
| DDQN · diferencial | 150/150 | 0,546 pp | 0,833 pp |
| DDQN · directa (−\|e\|) | 150/150 | **0,535 pp** | **0,797 pp** |

</div>

<div>

**Lectura.** Las dos completan todas las órdenes y difieren en ~0,01 pp: un empate práctico en las mismas 150 órdenes. En el detalle se ve la principal diferencia visible: la directa no compra en el primer step, y la diferencial sí.

</div>
</div>

<p class="small"><b>Por qué se mantiene la directa:</b> mide el objetivo con una sola penalización, no le da la regla del TWAP al agente y crece con la distancia al plan, que será el freno necesario en el ejercicio 4. Además tiene detrás una calibración más amplia (sección 6). La comparación no aísla solo la recompensa: también cambian la primera compra, los hiperparámetros y el presupuesto de entrenamiento.</p>

# 8. Conclusiones y cifras para la exposición

<table>
<thead><tr><th>Afirmación</th><th>Cifra que la sostiene</th><th>Dónde</th></tr></thead>
<tbody>
<tr><td>Con −|e|, la política óptima es un TWAP</td><td>Redondeo 0,521 pp, mejor que el TWAP del enunciado (0,852) y el aleatorio (4,42)</td><td>Sección 2</td></tr>
<tr><td>El día y la hora no influyen</td><td>Recompensas idénticas con otros precios; ningún patrón frente a la hora</td><td>Secciones 2 y 4</td></tr>
<tr><td>El agente aprende el ritmo TWAP</td><td>0,535 pp, 0,257 títulos, CV 0,041, 99,0 % del plazo, 150/150 completas</td><td>Sección 4</td></tr>
<tr><td>Ha aprendido la regla, no otra cosa</td><td>Frontera paralela a la diagonal (+0,0084); la regla f = 0,008 da 0,535 pp</td><td>Sección 4.6</td></tr>
<tr><td>Generaliza a distintas N y V</td><td>Coincide con el óptimo para V ≈ 40–55 y se separa ≤ 0,07 pp en los extremos</td><td>Sección 4.5</td></tr>
<tr><td>Cuesta lo mismo que un TWAP</td><td>Correlación 0,994; diferencia −0,008 pb, IC ±0,071</td><td>Sección 5</td></tr>
<tr><td>El cambio lo causa la recompensa</td><td>Mismo estado, red y acciones: 27,9 pp en el ejercicio 1 frente a 0,535 pp</td><td>Secciones 4.1 y 4.6</td></tr>
<tr><td>γ se elige según cuándo llega la información</td><td>γ ≤ 0,9 ≈ 0,54–0,55 pp; γ ≥ 0,99 no aprende a comprar</td><td>Sección 6.1</td></tr>
<tr><td>La cola evita el premio por terminar</td><td>γ = 0,9 sin cola: 0,77 pp frente a 0,55 con ella</td><td>Sección 6.3</td></tr>
</tbody>
</table>

<div class="box pregunta qa">

<span class="lbl">Preguntas probables y respuesta corta</span>

**¿Por qué no hace exactamente lo mismo que el TWAP del enunciado?** Porque la recompensa premia ir lo más cerca posible del plan, y ese TWAP va siempre medio título adelantado. El óptimo de −|e| es el TWAP de redondeo. Los dos tienen la misma frecuencia y regularidad.

**¿Cómo sabéis que ha aprendido la regla del TWAP?** Por el mapa de la política: la frontera es la diagonal desplazada un 0,84 %. Una regla fija con ese umbral reproduce sus métricas.

**¿Por qué γ = 0,999 en el ejercicio 1 y 0,5 aquí?** En el ejercicio 1 la señal llegaba al final y había que propagarla. Aquí cada step recibe la suya, y un γ alto solo infla Q y entierra la diferencia entre acciones.

**¿Qué le falta para llegar al óptimo?** Saber el tamaño de la orden. Con (τ, ν) no se puede bajar de 0,535 pp; los 0,014 pp que faltan son coste de información, no de aprendizaje.

**¿Por qué evaluar en train?** La recompensa y la política solo dependen de (τ, ν), así que no hay nada del mercado que memorizar. Los 150 episodios de evaluación son órdenes distintas de las del entrenamiento (otra semilla).

**¿Mejora el coste?** No, ni lo pretende: compra en los mismos instantes que un TWAP y paga lo mismo. Mejorar el coste es el objetivo del ejercicio 4.

</div>

<p class="small"><b>Limitaciones:</b> un solo activo (Repsol, permitido por el enunciado); 3 semillas por configuración, así que las diferencias por debajo de ~0,02 pp son ruido; pesos del último episodio sin selección del mejor punto (ejercicios 3 y 4); un reentreno en otra máquina da cifras algo distintas (0,544 pp), y por eso se publican los pesos.</p>
