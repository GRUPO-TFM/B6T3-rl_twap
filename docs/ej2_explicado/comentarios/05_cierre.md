=== cierre ===
# Para cerrar

## Revisión crítica: texto frente a salidas

Todas las diferencias detectadas entre lo que dicen las celdas Markdown y lo que muestran las salidas guardadas. La mayoría se deben a que el notebook se reejecutó en el commit `c464152` (agente a 0,544 pp) y algunos textos se escribieron para la ejecución del commit `0ce110a` (0,535 pp). **Ninguna cambia las conclusiones.**

| Celda | El texto dice | La salida o el código dicen | Explicación |
|---|---|---|---|
| 0, 40 | Correlación del slippage 0,994; diferencia −0,01 pb | 0,9954 y −0,021 pb (celda 39) | Cifras de la ejecución anterior (0,9936 y −0,008) |
| 0, 6 | El código se muestra en celdas `%%writefile` | Las celdas 7, 9 y 19 son enlaces | El notebook se reorganizó. Este documento incluye el código |
| 12 | El aleatorio «deja órdenes incompletas» | 100 % completas (celda 11) | La exploración adaptativa siempre completa (celda 11) |
| 23 | «Los pesos guardados son los del episodio 300» | La celda 21 actual no guarda pesos | `ej2_ddqn.weights.h5` viene de la ejecución anterior (0,535 pp) |
| 37 | Frontera +0,008; «~60 títulos (0,5/0,0084)» | Frontera +0,0070 (celda 36) | Ejecución anterior. Hoy: ~71 títulos con 0,5/f, ~57 con la fórmula exacta |
| 37 | Diferencia con el óptimo de 0,014 pp | 0,544 − 0,521 = 0,023 pp | 0,014 era 0,535 − 0,521 |
| 33, 37 | Se separa del óptimo «en las órdenes extremas» | Sobre todo en las pequeñas (celda 34) | El exceso es ∝ c²/V (celda 34) |
| 42, 44, 46 | Columna «% tiempo usado» | Valores 0,99 | `run_config` guarda fracción, no % |
| guía de estudio | 0,535 pp para la recompensa directa | 0,544 pp en la celda 25 | Pesos distintos (publicados frente a reentrenados) |
| 36 | «El redondeo exacto estaría en +0,5/V» | Más exacto: (0,5 − ρ)/V = 0,5/V − 1/N | Desfase de un step entre estado y recompensa |

<div class="box opinion">

<span class="lbl">Recomendación</span>
Antes de exponer conviene **alinear textos y salidas** de una de estas dos formas: (a) actualizar las cifras de las celdas 0, 12, 23, 37 y 40 a la ejecución actual, o (b) guardar los pesos al final de la celda 21 para que el apéndice y la guía usen el mismo agente que el notebook. Cualquiera de las dos elimina todas las discrepancias de la tabla salvo la de la columna de tiempo, que se arregla multiplicando por 100 en `run_config`.

</div>

## Valoración global

### Lo mejor resuelto

- **Diseño experimental limpio**: solo cambia la recompensa (y lo que ella obliga a cambiar). La comparación con el ejercicio 1 aísla su efecto.
- **Validar la recompensa antes de entrenar** (celdas 11 y 14): el óptimo es un TWAP y no depende del mercado.
- **Métricas de comportamiento independientes de la recompensa**: permiten comparar políticas entrenadas con recompensas y γ distintos.
- **Evaluación emparejada y curvas sin exploración**: las dos prácticas que más recomienda el profesor.
- **El mapa de la política** (celda 36): resume en una imagen qué ha aprendido la red y lo compara con el ejercicio 1.
- **Hiperparámetros con hipótesis y experimentos**: γ, buffer y la cola, con 3 semillas y conclusiones prudentes.
- **La recompensa de cola**: una idea propia, bien razonada y confirmada con un experimento diseñado para ello.

### Lo mejorable

- Las cifras desactualizadas de la tabla anterior.
- La tensión entre la crítica a la recompensa diferencial («γ deja de importar») y el hallazgo de que con −|e| γ ∈ [0; 0,9] da lo mismo. Conviene tener la respuesta preparada (celda 43).
- La elección de 50.000 frente a 150.000 es un empate estadístico. Presentarla como tal.
- El panel izquierdo de la celda 22 (symlog) es difícil de leer.
- No se guardan los pesos del agente que se presenta.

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

Los cuatro episodios extremos de la celda 30 siguen la diagonal. En la celda 34 el error del agente sigue al del óptimo frente a N y V. Solo se separa un poco en las órdenes pequeñas, porque V no está en el estado y una frontera única no puede ser exacta para todos los tamaños.
</div>

<div class="qa">
<div class="q">9. ¿Por qué el agente no consigue mejor precio que el TWAP?</div>

Porque no se le ha pedido: replica un TWAP, y por eso paga lo que un TWAP (correlación 0,995 episodio a episodio, celda 39). Además, solo ve tiempo y volumen restantes. Para batir al TWAP haría falta información del mercado en el estado (ejercicio 4).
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

Hacia el episodio 100–120, con ε todavía en 0,37–0,24. Lo sabemos por la evaluación sin exploración cada 20 episodios (celdas 21 y 22). La curva de recompensa del entrenamiento no lo dice, porque mezcla lo aprendido con la exploración.
</div>

<div class="qa">
<div class="q">13. ¿Qué haríais para llegar al óptimo exacto?</div>

Dar a la red el tamaño de la orden y la duración (normalizados), porque la frontera exacta es ν − τ &gt; 0,5/V − 1/N. La ganancia máxima es de ~0,014 pp de media (lo que cuesta la mejor frontera única frente al óptimo), así que no compensa añadir variables en este ejercicio.
</div>

<div class="qa">
<div class="q">14. ¿Por qué un buffer de 50.000 si 150.000 sale algo mejor?</div>

La diferencia (0,009 pp) es menor que la variación entre semillas: es un empate. 50.000 sigue la regla de unas 100 partidas y no depende de recordarlo todo. En la primera versión, 150.000 dejó una semilla con órdenes incompletas porque nunca olvidaba los episodios aleatorios del principio.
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
