=== cierre ===
# Para cerrar

## Revisión crítica: texto frente a salidas

Todas las diferencias detectadas entre lo que dicen las celdas Markdown y lo que muestran las salidas guardadas. Desde la PR #7 el notebook carga los pesos publicados (celda 21), y **todas las cifras de los textos coinciden con las salidas, con el apéndice y con la guía de estudio**. Quedan cuatro detalles menores, y **ninguno cambia las conclusiones**.

| Celda | El texto dice | La salida o el código dicen | Explicación |
|---|---|---|---|
| 0, 6 | El código se muestra en celdas `%%writefile` | Las celdas 7, 9 y 19 son enlaces | El notebook se reorganizó. Este documento incluye el código |
| 12 | El aleatorio «deja órdenes incompletas» | 100 % completas (celda 11) | La exploración adaptativa siempre completa (celda 11) |
| 42, 44, 46 | Columna «% tiempo usado» | Valores 0,99 | `run_config` guarda fracción, no % |
| 36, 37 | «El redondeo exacto estaría en +0,5/V»; «~60 títulos (0,5/0,0084)» | Más exacto: (0,5 − ρ)/V = 0,5/V − 1/N, que da ~48 títulos | Desfase de un step entre estado y recompensa |

<div class="box opinion">

<span class="lbl">Recomendación</span>
Los cuatro detalles se arreglan en pocos minutos: cambiar «celdas `%%writefile`» por «enlaces» en las celdas 0 y 6, quitar «deja órdenes incompletas» de la celda 12, multiplicar por 100 `pct_time_used` en `run_config` (o renombrar la columna) y, si se quiere precisión, citar la frontera exacta en las celdas 36 y 37. Y una advertencia para la exposición: si alguien reentrena con `REENTRENAR = True` en otra máquina, las cifras cambiarán un poco (celda 21).

</div>

## Valoración global

### Lo mejor resuelto

- **Diseño experimental limpio**: solo cambia la recompensa (y lo que ella obliga a cambiar). La comparación con el ejercicio 1 aísla su efecto.
- **Validar la recompensa antes de entrenar** (celdas 11 y 14): el óptimo es un TWAP y no depende del mercado.
- **Métricas de comportamiento independientes de la recompensa**: permiten comparar políticas entrenadas con recompensas y γ distintos.
- **Evaluación emparejada y curvas sin exploración**: las dos prácticas que más recomienda el profesor.
- **El mapa de la política** (celda 36): resume en una imagen qué ha aprendido la red y lo compara con el ejercicio 1.
- **Hiperparámetros con hipótesis y experimentos**: γ, buffer y la cola, con 3 semillas y conclusiones prudentes.
- **Resultados reproducibles en cualquier máquina**: el notebook carga los pesos publicados y el historial de su entrenamiento, y deja el reentreno detrás de un interruptor (`REENTRENAR`).
- **La recompensa de cola**: una idea propia, bien razonada y confirmada con un experimento diseñado para ello.

### Lo mejorable

- Los cuatro detalles de la tabla anterior.
- La tensión entre la crítica a la recompensa diferencial («γ deja de importar») y el hallazgo de que con −|e| γ ∈ [0; 0,9] da lo mismo. Conviene tener la respuesta preparada (celda 43).
- La elección de 50.000 frente a 150.000 es un empate estadístico. Presentarla como tal.
- El panel izquierdo de la celda 22 (symlog) es difícil de leer.

### Lo que este ejercicio deja preparado para los siguientes

- **Ejercicio 3** (ε adaptativo): la política se aprende con ε ≈ 0,37 (celda 21). Hay margen para reducir ε según la mejora, y la evaluación periódica sin exploración ya está programada.
- **Ejercicio 4**: la recompensa en pp y creciente con la distancia es el «freno» natural para combinarla con un término de precio (idea A). V/N en el estado cerraría la pequeña distancia al óptimo.

## Preguntas probables en la exposición

<div class="qa">
<div class="q">1. ¿Por qué no basta la recompensa del ejercicio 1 para obtener un TWAP?</div>

Porque mide el coste de cada compra frente al VWAP, y sin poder predecir el precio comprar antes o después cuesta lo mismo en media. No le da al agente ninguna razón para repartir la orden. Con γ &lt; 1, y como cada compra cuesta de media medio spread, aplazar siempre parece mejor. El agente espera y compra al final (frontera vertical, celda 36).
</div>

<div class="qa">
<div class="q">2. ¿Qué recompensa usáis y por qué esa?</div>

−|e|: la distancia al plan TWAP en puntos porcentuales de la orden, medida tras cada acción. Mide directamente lo que define un TWAP, su óptimo es un TWAP (celda 11) y no depende del mercado (celda 14). En pp es función del estado (e = 100·(τ − ν)) y vale para cualquier orden. Crece con la distancia, que es lo que hará falta en el ejercicio 4.
</div>

<div class="qa">
<div class="q">3. ¿Por qué vuestro agente no hace exactamente lo mismo que el TWAP del enunciado?</div>

Porque el óptimo de nuestra recompensa es un TWAP que **redondea** el plan (va entre −0,5 y +0,5 títulos), mientras que el del enunciado va siempre entre 0 y 1 título adelantado. Los dos compran con la misma frecuencia y regularidad. El enunciado pide un comportamiento similar, y el nuestro está más centrado en el plan.
</div>

<div class="qa">
<div class="q">4. ¿Qué es la recompensa de cola y por qué hace falta?</div>

Si la orden se completa antes de tiempo, se cobra de golpe la penalización descontada de los steps que faltan. Sin ella, terminar sería una forma de dejar de pagar penalizaciones. Con γ = 0,9 y sin cola, dos de tres semillas aprenden a «escapar» y empeoran de 0,55 a 0,77 pp (celda 46).
</div>

<div class="qa">
<div class="q">5. ¿Por qué γ = 0,5? ¿No era mejor 0,999 en el ejercicio 1?</div>

γ depende de cuándo llega la información. Aquí cada step recibe su recompensa y la mejor decisión de cada step es también la mejor del episodio, así que no hace falta mirar lejos. γ de 0 a 0,9 da lo mismo; desde 0,95 la escala de Q crece (≈ r/(1 − γ)), la diferencia entre acciones se pierde y el aprendizaje se rompe. Elegimos 0,5 en el centro de la zona estable.
</div>

<div class="qa">
<div class="q">6. Si γ = 0 funciona igual, ¿esto es realmente aprendizaje por refuerzo?</div>

Con esta recompensa el problema es casi miope: la decisión greedy es la óptima (celda 9). Eso lo hace fácil de aprender, y es una propiedad del diseño, no un defecto. Mantenemos γ = 0,5 para conservar algo de visión hacia delante, que será útil cuando en el ejercicio 4 se añadan términos de precio cuyo efecto no es inmediato.
</div>

<div class="qa">
<div class="q">7. ¿Cómo sabéis que funciona para distintos días y horas?</div>

Por construcción: ni el estado ni la recompensa usan datos de mercado. Lo comprobamos cambiando todos los precios de un episodio: las 493 recompensas salen idénticas (celda 14). Además, el error no muestra ningún patrón frente a la hora (celda 34).
</div>

<div class="qa">
<div class="q">8. ¿Y para distintas duraciones y tamaños?</div>

Los cuatro episodios extremos de la celda 30 siguen la diagonal. En la celda 34 el error del agente sigue al del óptimo frente a N y V. Solo se separa un poco en las órdenes extremas (algo más en las grandes), porque V no está en el estado y una frontera única no puede ser exacta para todos los tamaños.
</div>

<div class="qa">
<div class="q">9. ¿Por qué el agente no consigue mejor precio que el TWAP?</div>

Porque no se le ha pedido: replica un TWAP, y por eso paga lo que un TWAP (correlación 0,994 episodio a episodio, celda 39). Además, solo ve tiempo y volumen restantes. Para batir al TWAP haría falta información del mercado en el estado (ejercicio 4).
</div>

<div class="qa">
<div class="q">10. ¿Por qué tratáis el fin del tiempo como estado terminal?</div>

Porque el tiempo restante τ está en el estado. El final en t = N es parte real del problema, no un corte artificial del simulador. Cuando τ = 0 el valor de continuar es realmente 0.
</div>

<div class="qa">
<div class="q">11. ¿Por qué quitasteis la compra forzada del primer step?</div>

Para que todo lo que se ve venga de la recompensa (con ella el agente empieza un título adelantado sin haberlo decidido) y porque todos los episodios empiezan en el mismo estado: con la compra forzada, Q(s₀, esperar) no se entrenaría nunca.
</div>

<div class="qa">
<div class="q">12. ¿Cuándo aprende el agente y cómo lo sabéis?</div>

Hacia el episodio 100, con ε todavía en 0,37. Lo sabemos por la evaluación sin exploración cada 20 episodios (celdas 21 y 22). La curva de recompensa del entrenamiento no lo dice, porque mezcla lo aprendido con la exploración.
</div>

<div class="qa">
<div class="q">13. ¿Qué haríais para llegar al óptimo exacto?</div>

Dar a la red el tamaño de la orden y la duración (normalizados), porque la frontera exacta es ν − τ &gt; 0,5/V − 1/N. La ganancia máxima es de ~0,014 pp de media (lo que cuesta la mejor frontera única frente al óptimo), así que no compensa añadir variables en este ejercicio.
</div>

<div class="qa">
<div class="q">14. ¿Por qué un buffer de 50.000 si 150.000 sale algo mejor?</div>

La diferencia (0,009 pp) es menor que la variación entre semillas: es un empate. 50.000 sigue la regla de unas 100 partidas y no depende de recordarlo todo. En la primera versión, 150.000 dejó una semilla con órdenes incompletas porque nunca olvidaba los episodios aleatorios del principio.
</div>

<div class="qa">
<div class="q">15. ¿Por qué el notebook carga pesos en vez de entrenar?</div>

Porque TensorFlow no entrena de forma idéntica en todas las máquinas: con la misma semilla, otro hardware dio un agente a 0,544 pp en lugar de 0,535. Las conclusiones no cambian, pero las cifras dejarían de coincidir con los textos y con el apéndice. Publicar los pesos y el historial hace que cualquiera obtenga las mismas salidas. Para entrenar desde cero basta con `REENTRENAR = True` (menos de un minuto).
</div>

## Glosario

| Término | Significado |
|---|---|
| Orden CARE | Orden de un cliente que el bróker ejecuta con discrecionalidad dentro de un plazo |
| Orden hija | Cada una de las órdenes pequeñas (aquí de 1 título) en que se trocea la orden |
| `ask1` / `bid1` | Mejor precio de venta / de compra del libro |
| *mid* | Precio medio entre `ask1` y `bid1` |
| VWAP | Precio medio del mercado ponderado por volumen |
| TWAP | Algoritmo que reparte la orden uniformemente en el tiempo |
| Slippage | 10⁴ × (precio medio pagado / VWAP − 1), en pb. En compras, positivo es malo |
| pb | Punto básico: 0,01 % |
| pp (de la orden) | Punto porcentual del tamaño de la orden |
| ρ | Ritmo del plan, V/N títulos por step |
| d, e | Desviación respecto al plan, en títulos y en pp |
| τ, ν | Tiempo restante y volumen restante, en fracción (el estado) |
| Q(s, a) | Valor esperado de tomar a en s y actuar bien después |
| Double DQN | DQN en el que la red principal elige la acción siguiente y la red objetivo la valora |
| Red objetivo | Copia congelada de la red que se refresca cada cierto número de steps |
| Replay buffer | Memoria FIFO de experiencias de la que se muestrean lotes de entrenamiento |
| CER | *Combined experience replay*: cada lote incluye la experiencia más reciente |
| ε-greedy | Explorar con probabilidad ε y actuar de forma greedy con 1 − ε |
| *Bootstrapping* | Usar la estimación de Q del estado siguiente para construir el objetivo |
| *terminated* / *truncated* | Fin natural del episodio / fin por límite de tiempo |
| Recompensa de cola | Penalización de los steps restantes cobrada al completar la orden antes de tiempo |
| TWAP de redondeo | Política óptima de −\|e\|: compra si eso deja la posición más cerca del plan |
| CV | Coeficiente de variación: desviación típica / media |
| Frontera de decisión | Línea del plano (τ, ν) que separa la zona de compra de la de espera |
