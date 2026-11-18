# Guion para presentar los ejercicios 1 y 4

**Presentación:** `docs/presentacion_rl_ejecucion.html`, la versión que está en `main` (commit `73a19a3`, fusionado
en `4cbc2ce`). Se abre en cualquier navegador y funciona sin conexión.

- **← / →**: pasar diapositivas · **G**: abrir el guion corto debajo de cada diapositiva · **T**: tema claro u oscuro.
- **Tus diapositivas:** la **3 y la 4** (ejercicio 1) y la **9 y la 10** (ejercicio 4).
- **Tiempo previsto:** 35 + 35 s para el ejercicio 1 y 45 + 50 s para el ejercicio 4, unos **2 min 45 s** en total.
  Este documento es más largo que eso: sirve para entender cada diapositiva y responder preguntas. Lo que hay que
  decir en voz alta está en los recuadros **"Qué decir"**.

---

## 0. Glosario: todas las variables y sus unidades

### El problema

| Símbolo o nombre | Qué es | Unidad / rango |
|---|---|---|
| **Orden CARE** | La orden del cliente que hay que comprar en un plazo | — |
| **V** (`vol_care`) | Títulos que hay que comprar | 30–75 títulos |
| **N** (`episode_bins`) | Pasos (decisiones) que dura la orden | 400–600 pasos |
| **Paso** (`step`, *bin*) | Cada momento de decisión. Hay uno cada 5 s | 5 segundos |
| **Episodio** | Una orden completa, del primer paso al último. Se entrena y se evalúa con miles de ellos | — |
| **Acción** | Lo que decide el agente en cada paso: **0 = esperar**, **1 = comprar 1 título** | 0 o 1 |
| **ρ** (rho) = V / N | Ritmo del plan: títulos por paso. Con V = 50 y N = 500, ρ = 0,1: una compra cada 10 pasos | títulos / paso |

### El libro de órdenes (el mercado)

| Nombre | Qué es | Unidad |
|---|---|---|
| **ask** (`ask1`) | El mejor precio al que alguien vende. Comprar "cruzando el spread" es comprar a este precio | € |
| **bid** (`bid1`) | El mejor precio al que alguien compra | € |
| **spread** = ask − bid | Hueco entre los dos. En Repsol casi siempre es de **1 o 2 ticks** | ticks |
| **tick** | Mínimo salto de precio: **0,005 €**. Sobre ~15 €, **1 tick ≈ 3,3 pb** | € |
| **mid** (precio medio) = (ask + bid) / 2 | Punto medio del spread | € |
| **vask1, vbid1** | Títulos ofrecidos al ask y pedidos al bid | títulos |
| **Desequilibrio** (*imbalance*) = (vbid1 − vask1) / (vbid1 + vask1) | > 0: hay más compradores esperando (el precio tiende a **subir**); < 0: más vendedores (tiende a **bajar**) | entre −1 y +1 |
| **Q1…Q5** (quintiles) | El desequilibrio ordenado en 5 grupos del mismo tamaño: Q1 = el más vendedor, Q5 = el más comprador | — |
| **Tendencia** (*drift*) | Cuánto sube o baja el precio durante la orden | pb |

### Las métricas

| Nombre | Qué es | Unidad | Cómo leerla |
|---|---|---|---|
| **pb** (punto básico) | 0,01 % del precio. Sobre 15 €, 1 pb = 0,0015 € por título | — | — |
| **pp** (punto porcentual) | Unidad de la distancia al plan: 1 pp = 1 % de la orden | — | Con V = 50, ir 1 título por detrás = 2 pp |
| **VWAP de mercado** | Precio medio al que ha negociado todo el mercado durante la orden, ponderado por volumen | € | Es la referencia de precio |
| **Slippage** = (precio medio pagado / VWAP − 1) × 10.000 | Cuánto pagamos de más frente al VWAP | **pb** | **Menos es mejor.** El TWAP paga ~1,7–2,2 pb ≈ medio spread |
| **TWAP** | El algoritmo de referencia: reparte las compras de forma uniforme en el tiempo | — | — |
| **Plan TWAP** | Cuántos títulos deberíamos llevar comprados en cada paso: ρ · t | títulos | — |
| **d** = x − ρ · t | Desviación respecto al plan: títulos comprados (x) menos los del plan | títulos | > 0 adelantado, < 0 retrasado |
| **e** = 100 · d / V | La misma desviación en % de la orden | **pp** | — |
| **\|e\| medio** ("distancia al plan") | Media de \|e\| en todos los pasos de la orden | **pp** | **Menos es más fiel al plan.** El TWAP del enunciado: 0,85 pp |
| **% completas** | Órdenes que se terminan de comprar dentro del plazo | % | Debe ser 100 % |
| **Diferencia emparejada** | Slippage de un agente menos el del TWAP **en la misma orden**, y luego la media | pb | Negativa = más barato que el TWAP |
| **IC 95 %** (intervalo de confianza) | Rango en el que está la diferencia real con un 95 % de confianza | pb | Si **no incluye el 0**, la diferencia es fiable |
| **% de órdenes en que mejora** | En cuántas de las órdenes de test el agente paga menos que el TWAP | % | — |

### El agente (RL)

| Nombre | Qué es | Valor usado |
|---|---|---|
| **Estado** | Lo que ve el agente para decidir | ej. 1: (τ, ν); ej. 4: (τ, ν, spread, desequilibrio) |
| **τ** (tau) | Tiempo restante, en fracción del plazo | de 1 (inicio) a 0 (final) |
| **ν** (nu) | Volumen restante, en fracción de la orden | de 1 a 0 |
| **Recompensa** | La "nota" que recibe en cada paso; el agente aprende a maximizar su suma | ej. 1: −coste frente al VWAP (pb); ej. 4: −\|e\| − λ·c |
| **DDQN** (Double Deep Q-Network) | Red neuronal que estima, para cada estado, cuánto vale esperar y cuánto comprar; elige la mayor. "Double" = una red elige la mejor acción futura y otra la valora, para no sobrestimar | 2 capas × 64 neuronas ReLU |
| **γ** (gamma), *factor de descuento* | Cuánto pesa el futuro: γ ≈ 1 mira hasta el final de la orden; γ bajo, solo lo inmediato | ej. 1: 0,999; ej. 4: 0,9 |
| **α** (alfa), *tasa de aprendizaje* | Tamaño de cada ajuste de la red | 10⁻³ |
| **ε** (épsilon), *exploración* | Probabilidad de hacer una acción al azar en vez de la que cree mejor, para descubrir cosas | baja de 1 a 0,05 |
| **Buffer** (*replay buffer*) | Memoria de experiencias pasadas de la que se entrena al azar | ej. 1: 100.000; ej. 4: 50.000 |
| **Semilla** | Número que fija el azar. Mismas semillas = mismos episodios. Usamos 2–3 por configuración para ver si un resultado es robusto | — |
| **Mejor checkpoint** | Durante el entrenamiento, cada 20 episodios se evalúa en validación y se guarda la mejor red | — |

### Los datos

| Conjunto | Días | Para qué |
|---|---|---|
| **Train** | 60 días de 2018 | Entrenar |
| **Validación** | 30 días, enero–febrero de 2019 | Elegir hiperparámetros |
| **Test** | 30 días, febrero–marzo de 2019 | Solo el resultado final; no se usa para decidir nada |
| **Abril de 2019** | 20 días (solo en la ampliación del ej. 4) | Datos que no ha usado ningún ejercicio |

---

## 0.1 Resumen de la configuración del entrenamiento

### Lo común a los dos ejercicios
- **Algoritmo:** Double DQN.
  - **La red:** recibe el estado → capa de 64 neuronas ReLU → capa de 64 neuronas ReLU → 2 salidas: Q(esperar) y Q(comprar).
  - **El "Double":** una red elige la mejor acción futura y otra (la **red objetivo**) la valora, para no sobrestimar.
- **Ajuste de la red:**
  - optimizador Adam con **α = 10⁻³**, minimizando el error cuadrático medio;
  - cada **8 pasos** aprende con un **lote de 32** experiencias sacadas al azar de la memoria (*buffer*). Cada experiencia se reutiliza unas 4 veces;
  - cada **80 pasos** se copia la red principal en la red objetivo.
- **Episodio:** una orden simulada en un día y una hora al azar de **train (60 días de 2018)**.
  - Dura N = 400–600 pasos de 5 s (unos 500 de media) y hay que comprar V = 30–75 títulos.
  - Ejemplo de cuenta: 100.000 pasos ÷ ~500 pasos por orden ≈ 200 órdenes.
- **ε (exploración):**
  - **Cuánto explora:** en cada paso, con probabilidad ε hace una acción al azar y, si no, la que su red considera mejor (la de mayor Q).
  - **Calendario:** ε empieza en **1** (todo al azar) y baja **en línea recta**, un poco al final de cada orden, hasta **0,05**; luego se queda ahí. Nunca baja de 0,05.
  - **Qué hace al explorar:** no tira una moneda. Compra con probabilidad **títulos pendientes / pasos restantes**, el ritmo justo para acabar a tiempo (exploración "dirigida"). Una moneda al 50 % compraría la orden en el primer 20 % del plazo, y una probabilidad fija deja la mitad sin terminar.
  - **Al evaluar (validación y test), ε = 0:** nunca explora.
- **Evaluación:** sin exploración, en **órdenes fijas** (semillas fijas). Todas las políticas se miden en las mismas órdenes y se comparan orden a orden (diferencia emparejada con IC 95 %).

### Ejercicio 1

| Pieza | Valor |
|---|---|
| Estado | τ (tiempo restante) y ν (volumen restante), en fracción |
| Recompensa | En cada compra, el ahorro frente al VWAP de la orden (pb × fracción de la orden). Sumada en una orden = −slippage. Si al final quedan títulos: se compran al último ask + multa de **50 pb × fracción pendiente** |
| Antes de entrenar | Memoria llena con **100.000 pasos** de exploración pura (≈ 200 órdenes al azar) |
| Episodios de entrenamiento | **400** |
| ε | De 1 a 0,05 en los primeros **240** episodios (el 60 %); 0,05 en los 160 restantes |
| γ | **0,999** (mira ~1.000 pasos: ve la multa del final) |
| Buffer | **100.000** pasos |
| Neuronas | 64 por capa |

**Cómo se eligió:**
- **Rejilla:**
  - 3 γ (0,95; 0,99; 0,999) × 2 α (10⁻³; 10⁻⁴) × 2 tamaños de red (16; 64) × 2 buffers (20.000; 100.000) = **24 configuraciones**;
  - × 2 semillas = **48 entrenamientos** de 400 episodios;
  - criterio: **retorno medio en 150 órdenes fijas de validación**;
  - 13 de 24 configuraciones no completan las órdenes: con γ bajo no ven la multa y con α bajo tardan demasiado en aprenderla (miopía).
- **Tamaño de la red:** 4, 8, 16, 32 y 64 neuronas × 3 semillas. Con 4 ya completa; con 64 el resultado es el más estable entre semillas.
- **Número de episodios:** 400, 800 y 1.200 × 3 semillas. Entrenar más no mejora.
- **Evaluación final:** 300 órdenes en cada conjunto (train, validación y test), frente al TWAP.

### Ejercicio 4

| Pieza | Valor |
|---|---|
| Estado | τ, ν, **spread** y **desequilibrio** del libro (4 entradas a la red) |
| Recompensa | **r = −\|e\| − λ · c**: distancia al plan TWAP (pp) más λ veces el coste de la compra frente al ask medio de los 10 pasos siguientes (pb). Al final, multa **P = 10** por cada pp de la orden sin comprar |
| Antes de entrenar | **12.500 pasos** de exploración pura (≈ 25 órdenes) |
| Episodios de entrenamiento | **300** |
| ε | De 1 a 0,05 en los primeros **150** episodios (el 50 %); 0,05 en los 150 restantes |
| γ | **0,9** |
| λ | **3** |
| Buffer | **50.000** pasos |
| Mejor checkpoint | Cada **20 episodios** se evalúa sin exploración en **20 órdenes fijas de validación** y se guarda la mejor red. El agente final es esa red, no la del último episodio |
| Agente final | Semilla 0 |

**Cómo se eligió:**
- **Heredado del ejercicio 2:** buffer, 300 episodios y ε en el 50 % del entrenamiento. Allí se eligieron con barridos y 3 semillas; el agente converge hacia el episodio 150.
- **Experimentos propios del ejercicio 4:** 3 semillas cada uno, medidos en **150 órdenes de validación**:
  - **λ ∈ {0; 1; 3; 10; 30}:** λ = 3 es el más oportunista que completa el 100 %;
  - **multa P ∈ {0; 10}:** sin multa deja órdenes a medias;
  - **γ ∈ {0,5; 0,9}:** 0,9 es más fiable;
  - **variables extra** (volatilidad y flujo de órdenes): no mejoran.
- **Evaluación final:** las **mismas 150 órdenes de test** para todas las políticas: TWAP, DDQN del ejercicio 2, regla a mano y DDQN del ejercicio 4.
- **Ampliación de órdenes en el bid:** **no hay entrenamiento nuevo**. Los mismos agentes deciden cuándo comprar en las mismas 150 órdenes; solo cambia cómo se ejecuta cada compra.

**Cómo decirlo en una frase:** "Usamos la misma red en todos los ejercicios: dos capas de 64 neuronas. Cada agente se
entrena con 300–400 órdenes simuladas de 2018. La exploración empieza al 100 % y baja hasta el 5 %, y cuando explora
compra al ritmo justo para terminar. Los hiperparámetros se eligieron en validación con varias semillas, y el test
solo se usó para el resultado final."

---

## Diapositiva 3 · Ejercicio 1 · Cómo llegamos al agente

**Titular:** "Recompensa de precio: lo difícil no fue la red, fue explorar y no ser miope".

### Qué es el ejercicio 1
Montar el entorno y entrenar un DDQN con la recompensa del taller: en cada compra, **lo que se ahorra frente al VWAP
del episodio** (en pb). El agente solo ve **τ** (tiempo restante) y **ν** (volumen restante). No ve el mercado.

### Cómo leer el gráfico de la izquierda (rejilla de hiperparámetros)
- **Cada punto es un entrenamiento completo:** 24 combinaciones de hiperparámetros × 2 semillas = 48 puntos.
  - Combinaciones: **γ** ∈ {0,95; 0,99; 0,999} × **α** ∈ {10⁻³; 10⁻⁴} × **neuronas** ∈ {16; 64} × **buffer** ∈ {20.000; 100.000}.
- **Eje horizontal:** % de órdenes que el agente **completa** en validación. Solo valen los puntos de la derecha, en 100 %.
- **Eje vertical:** **slippage medio** en pb. **Abajo es mejor** (paga menos).
- **Línea horizontal:** el TWAP en validación, **2,21 pb**.
- **Punto negro "elegida":** γ = 0,999, α = 10⁻³, buffer 100.000, 64 neuronas.
- **Lectura:** muchos puntos están a la izquierda: **no completan las órdenes**, y por eso no sirven aunque paguen poco.
  Al pasar el ratón por un punto se ven sus hiperparámetros.

### Cómo leer la tabla "1 · Exploración"
Cuando el agente explora (ε), tiene que elegir al azar entre esperar y comprar. **Cómo** se tira ese azar importa mucho:

| Columna | Qué significa | Unidad |
|---|---|---|
| Regla al explorar | Cómo se elige la acción al azar | — |
| Completas | % de órdenes que esa política al azar termina | % |
| Tiempo usado | En qué % del plazo termina de comprar | % del plazo |

- **Moneda al 50 %:** compra la mitad de los pasos → termina toda la orden en el primer **20 %** del plazo. Calendario irreal.
- **p fijo = V/N** (comprar con probabilidad igual al ritmo del plan): por azar deja la mitad de las órdenes sin acabar (**54 %** completas).
- **p = pendientes / pasos restantes** (la elegida, resaltada): siempre completa (**100 %**) y usa el **98 %** del plazo. Genera calendarios realistas para que el agente aprenda de ellos.

### Las dos tarjetas de la derecha
- **"2 · Miopía":** 13 de las 24 configuraciones no completan. **Comprar cuesta ya** (pagas el precio), mientras que
  **no comprar solo cuesta al final** (te obligan a comprar todo de golpe). Con **γ bajo** el agente no "ve" ese
  coste final y deja de comprar. Hace falta **γ = 0,999**.
- **"3 · ¿Más red o más episodios?":** con 4 neuronas ya completa. **64 neuronas** es lo más **estable entre semillas**:
  la desviación típica del slippage entre semillas es 0,07 pb, frente a 0,14–0,60 pb con otros tamaños. Entrenar
  más episodios (800 o 1.200) no mejora.

> **Qué decir (≈35 s)**
> "El ejercicio 1 era montar el entorno y entrenar un Double DQN con la recompensa del taller: el ahorro de cada compra
> frente al VWAP. Lo difícil no fue la red. Primero, la exploración: si al explorar se tira una moneda, el agente
> compra toda la orden en el primer 20 % del tiempo; con una probabilidad fija, deja la mitad sin terminar. Usamos
> pendientes entre pasos restantes, que da calendarios realistas. Segundo, la miopía: en esta rejilla cada punto es
> un entrenamiento, y 13 de las 24 configuraciones no completan, porque comprar cuesta ya y no comprar solo cuesta al
> final. Hace falta γ = 0,999. Y 64 neuronas da el resultado más estable entre semillas."

### Puntos clave
1. El problema no estaba en la red, sino en **la exploración** y en **la miopía** (γ).
2. **Un agente que no completa la orden no sirve**, aunque pague poco.
3. Cada decisión se tomó con **varias semillas**: una diferencia menor que el ruido entre semillas no cuenta.

---

## Diapositiva 4 · Ejercicio 1 · Resultados

**Titular:** "Completa el 100 % de las órdenes… esperando y comprando casi todo de golpe al final".

### Cómo leer el gráfico de la izquierda (la misma orden, dos políticas)
- **Una sola orden de test:** 26 de febrero de 2019 a las 14:08, **V = 56 títulos** en **N = 501 pasos** (~42 min).
- **Eje horizontal:** paso (cada uno, 5 s). **Eje vertical:** títulos comprados acumulados (de 0 a 56).
- **TWAP (negro, discontinuo):** una escalera recta. Compra a ritmo constante.
- **DDQN ej. 1 (naranja):** casi plano hasta el ~70 % del plazo y luego **casi vertical**: compra el 75 % de la orden
  entre los pasos 362 y 410.
- **Resultado en esta orden:** el TWAP paga **2,21 pb**; el DDQN, **7,36 pb**.

### Cómo leer el gráfico de la derecha (DDQN − TWAP por conjunto)
- **Qué mide cada barra:** slippage del DDQN menos slippage del TWAP, **en la misma orden**, promediado en **300 órdenes**
  de cada conjunto. Unidad: **pb**.
- **Positivo = el DDQN paga más.** Negativo = paga menos.
- **Barras de error:** IC 95 % emparejado. **Si cruzan el 0, no hay diferencia fiable.**

| Conjunto | DDQN − TWAP | IC 95 % | Subida media del precio en la orden | Lectura |
|---|---|---|---|---|
| Train | −0,05 pb | [−1,54; +1,50] | +1,4 pb | Empate |
| Validación | +0,20 pb | [−1,08; +1,55] | +1,4 pb | Empate |
| **Test** | **+1,31 pb** | **[+0,35; +2,26]** | **+3,8 pb** | **Paga más, y es fiable** (el intervalo no toca el 0) |

### El recuadro "Nos sorprendió"
- En la rejilla, la configuración elegida parecía **batir al TWAP** en validación: 1,75 pb frente a 2,21 pb.
- En test pagó **1,3 pb más** que el TWAP.
- **No era habilidad:**
  - **La tendencia del precio** explica el **52–62 %** de la diferencia entre agente y TWAP (es el R² de una regresión).
  - Descontada la tendencia, la ventaja es **≈ 0**.
- **Por qué:**
  - El agente compra tarde. Comprar tarde es una **apuesta a que el precio no sube**: si baja, gana; si sube, pierde.
  - En test el precio subió de media 3,8 pb por orden, más del doble que en train y validación, y el agente pagó esa subida.
  - Elegir el mejor de 48 entrenamientos en validación favorece al que tuvo **suerte con la tendencia** de esos días.

> **Qué decir (≈35 s)**
> "¿Qué aprendió? En esta orden de test, el TWAP reparte las compras; nuestro agente espera hasta el 70 % del plazo y
> compra casi todo de golpe. Aquí pagó 7,4 puntos básicos frente a 2,2 del TWAP. Lo que nos sorprendió: en la rejilla
> parecía batir al TWAP, pero en test, con 300 órdenes, pagó 1,3 puntos básicos más, con un intervalo que no incluye
> el cero. En test el precio subió 3,8 puntos básicos por orden, y quien compra tarde paga esa subida. Descontada la
> tendencia, empata. Con una recompensa solo de precio y sin ver el mercado, el agente no puede tener ventaja: hace
> una apuesta direccional. De ahí el ejercicio 2: hay que premiar el ritmo."

### Puntos clave
1. Completa las órdenes, pero **no las reparte**: espera y compra de golpe.
2. **Un buen resultado en validación puede ser suerte**: hay que confirmarlo en test, con muchas órdenes e intervalos de confianza.
3. **La recompensa solo de precio no dice cuándo comprar.** Sin información de mercado, aplazar es apostar.

### Preguntas probables
- **"¿Por qué no usar γ más bajo?"** Porque el agente se vuelve miope: no ve que dejar títulos pendientes le obligará a
  comprar todo al final, y deja de comprar (13 de 24 configuraciones fallaban así).
- **"¿Si el agente no ve el mercado, cómo puede comprar mejor que el TWAP?"** No puede. Solo puede cambiar el calendario,
  y eso es apostar a la tendencia. Es justo lo que vimos.
- **"¿Qué es un intervalo emparejado?"** Comparamos agente y TWAP en las mismas órdenes, orden a orden. Así se elimina
  el ruido de que unas órdenes sean más caras que otras.

---

## Diapositiva 9 · Ejercicio 4 · Diseño

**Titular:** "Seguir el plan, pero eligiendo el momento: primero miramos si el libro anticipa el precio".

### Qué es el ejercicio 4 (idea A del enunciado)
Partir del agente del ejercicio 2, que ya sigue el plan TWAP casi perfecto, y conseguir que **mejore el precio sin
alejarse del plan**. Para eso:
- se le da **información del libro**: el estado pasa de (τ, ν) a **(τ, ν, spread, desequilibrio)**;
- se añade a la recompensa un **término de precio**.

### Cómo leer el gráfico de la izquierda ("Cambio medio del ask en los 50 s siguientes")
- **Antes de entrenar nada, se miran los datos de train (2018):** ¿qué variables anticipan si el precio va a subir?
- **Qué mide cada barra:** cuánto cambia de media el **ask** en los **50 s siguientes** (10 pasos), en **pb**.
  - **Positivo:** el ask va a subir → conviene **comprar ya**.
  - **Negativo:** va a bajar → conviene **esperar**.
- **Primer grupo, por spread:**
  - **1 tick: +0,44 pb** (el 65 % del tiempo en 2018). Comprar ya.
  - **2 ticks: −0,84 pb**. Esperar: el spread tiende a cerrarse bajando el ask.
  - **3 o más ticks: −1,89 pb**. Esperar.
- **Segundo grupo, por quintil de desequilibrio** (Q1 = más vendedores … Q5 = más compradores):
  - de **−0,71 pb** en Q1 a **+0,81 pb** en Q5;
  - con más compradores en el libro, el precio tiende a subir.
- **Nota al pie:** la tendencia del último minuto **no anticipa nada** (correlación 0,008), así que no se usa.

### La tarjeta "Diseño" (las variables nuevas)
- **Estado:** τ, ν, **spread** y **desequilibrio**.
- **Recompensa:** **r = −|e| − λ · c**
  - **|e|:** distancia al plan en pp. Es la recompensa del ejercicio 2, que mantiene al agente pegado al plan.
  - **c:** coste de la compra frente al **ask medio de los 10 pasos siguientes** (50 s), en pb.
    - c > 0: ha comprado más caro que si hubiera esperado un poco.
    - Si se compra al azar, **c vale 0 de media**: no premia comprar menos, solo comprar mejor.
  - **λ** (lambda, `price_weight`): cuánto pesa el precio frente a seguir el plan.
- **Multa por pendiente P** (`pending_weight`) = 10: castigo al final por cada pp de la orden sin comprar.
- **γ = 0,9**, y se guarda el **mejor checkpoint** en validación.

### Cómo leer el gráfico de la derecha ("λ: el dial")
- **Eje horizontal:** distancia al plan, **|e| medio en pp**. Más a la derecha = menos fiel al plan.
- **Eje vertical:** **slippage en pb**. Más abajo = más barato.
- **Abajo a la izquierda es lo mejor.**
- **Puntos azules:**
  - los claros son cada semilla;
  - los fuertes son la media de 3 semillas para **λ = 0, 1, 3 y 10**;
  - la línea los une: es la **curva de compromiso**. Al subir λ, se paga menos pero se aleja del plan.
- **λ = 0** es el ejercicio 2: 0,55 pp y 2,16 pb.
- **λ = 3 (elegido):** 0,59 pp y 1,77 pb, con el 100 % de órdenes completas.
- **λ = 10:** 0,94 pp y 1,20 pb, pero se deja órdenes a medias (en la peor semilla solo completa el 39 %).
- **λ = 30:** se sale del gráfico (24 pp): deja de seguir el plan.
- **Círculos huecos: λ = 3 con más variables en el estado** (media de 3 semillas, validación). Muestran que más
  información no mejora el agente:

  | Variante | Distancia al plan | Slippage | Completas |
  |---|---|---|---|
  | Agente final (spread + desequilibrio) | 0,59 pp | 1,77 pb | 100 % |
  | + volatilidad de 5 min | 0,62 pp | 1,72 pb | 99,1 % |
  | + flujo de órdenes (OFI) | 0,64 pp | 1,69 pb | 99,3 % |
  | + las dos | 0,66 pp | 1,61 pb | 99,8 % |

  - Pagan algo menos, pero **se alejan más del plan**, y los tres puntos caen **sobre la curva de λ**.
  - Es decir, hacen lo mismo que subir un poco λ: son más oportunistas, no están mejor informados.
  - El objetivo del agente (su retorno) empeora en las tres. Por eso no entran en el agente final.
  - **Volatilidad:** cuánto se mueve el precio medio en los últimos 5 minutos.
  - **Flujo de órdenes (OFI):** cuánto volumen entra en el bid menos el que entra en el ask en los últimos 15 s. Es decir, cómo **cambia** el libro, no cómo está.
- **Referencias:**
  - **TWAP:** cuadrado, 0,85 pp y 2,21 pb.
  - **DDQN ej. 2:** rombo verde, 0,54 pp y 2,22 pb.
  - **Regla a mano:** estrella, 0,86 pp y 1,36 pb.

### Cómo leer la tabla "Lo que probamos" (todo en validación)

| Qué se probó | Resultado | Por qué importa |
|---|---|---|
| λ ∈ {0; 1; 3; 10; 30} | **λ = 3**: el más oportunista que aún completa el 100 %. Con λ = 10, hasta un 61 % sin completar | λ es el dial entre fiel y oportunista |
| Multa P ∈ {0; 10} | Sin multa, solo el 97,6 % completas: aprende a esperar y dejar órdenes a medias | Sin multa, esperar sale gratis |
| γ ∈ {0,5; 0,9} | 0,5 paga algo menos, pero es menos fiable (94 % completas en la peor semilla) | Se elige la opción fiable |
| Más variables: volatilidad, flujo de órdenes o ambas | Pagan 0,04–0,16 pb menos, pero se alejan del plan (0,62–0,66 pp) y caen sobre la curva de λ | Más información no es mejor agente: no entran |

> **Qué decir (≈45 s)**
> "En el ejercicio 4 elegimos la idea A: un TWAP que elige el momento de cada compra. Antes de entrenar miramos los
> datos: con spread de un tick, el ask tiende a subir; con dos o más, a bajar; y el desequilibrio del libro anticipa
> la dirección. La tendencia del último minuto no anticipa nada, así que no la usamos. El diseño: añadimos al estado
> spread y desequilibrio, y a la recompensa del ejercicio 2 le restamos λ por el coste de cada compra frente al ask
> medio del minuto siguiente. Ese coste vale cero de media si se compra al azar: no premia comprar menos, solo comprar
> mejor. λ es un dial: con cero tenemos el ejercicio 2; al subirlo, paga menos pero se aleja del plan. Elegimos 3,
> el más oportunista que todavía completa todas las órdenes. También probamos a darle más información, volatilidad y
> flujo de órdenes: son los círculos huecos. Pagan algo menos, pero se alejan del plan y caen sobre la misma curva:
> es como subir λ, no aprenden nada nuevo. Por eso el agente final solo ve spread y desequilibrio."

### Puntos clave
1. **Primero mirar los datos, después entrenar.** El spread y el desequilibrio anticipan el precio; la tendencia, no.
2. **λ es el dial** entre seguir el plan y buscar precio. Se eligió con 3 semillas en validación.
3. **La multa y γ = 0,9** evitan que el agente aprenda a dejar órdenes a medias.
4. **Más variables no mejoran el agente:** volatilidad y flujo de órdenes lo mueven por la curva de λ.

### Atención a una cifra
Esta diapositiva dice "spread de 1 tick el **65 %** del tiempo" (datos de **train, 2018**). En la ampliación de la
diapositiva 10 se habla del **75 %** (datos de **2019**). Las dos son correctas: son años distintos.

---

## Diapositiva 10 · Ejercicio 4 · Resultados

**Titular:** "El agente ahorra un 17 %, pero cómo se compra pesa más que cuándo".

### Cómo leer la tabla de arriba a la izquierda (150 órdenes de test)

| Columna | Qué es | Unidad | Mejor si… |
|---|---|---|---|
| Distancia al plan | \|e\| medio | pp | es baja |
| Completas | % de órdenes terminadas en plazo | % | es 100 % |
| Slippage | Pagado frente al VWAP | pb | es bajo |

| Política | Distancia | Completas | Slippage | Lectura |
|---|---|---|---|---|
| TWAP del enunciado | 0,85 pp | 100 % | 1,72 pb | La referencia |
| DDQN ej. 2 | 0,54 pp | 100 % | 1,74 pb | Sigue el plan mejor que el TWAP, mismo precio |
| **DDQN ej. 4** (resaltado) | **0,57 pp** | **98,7 %** | **1,43 pb** | **−17 % de slippage casi sin alejarse del plan.** 2 de 150 órdenes incompletas |
| Regla escrita a mano | 0,88 pp | 100 % | 1,00 pb | La más barata, pero sigue el plan algo peor |

**La regla escrita a mano** (`OpportunisticTWAP`) usa la misma información que el agente:
- si va **más de 1 título por detrás** del plan, compra siempre;
- si va **algo por detrás**, compra solo si el **spread es de 1 tick** y el **desequilibrio > 0** (dominan los compradores);
- si va al día o adelantada, espera;
- y si quedan tantos títulos como pasos, compra para completar la orden.

### Cómo leer el gráfico de debajo ("Slippage frente al TWAP, orden a orden")
- **Qué mide cada barra:** media de (slippage de la política − slippage del TWAP) en las **mismas 150 órdenes**, en **pb**.
- **Negativo = más barato** que el TWAP. Las barras de error son el **IC 95 %**. Entre paréntesis, el **% de órdenes
  en las que es más barato**.
- **DDQN ej. 2: ≈ 0.** Igual que el TWAP en precio.
- **DDQN ej. 4: −0,29 pb (79 %).** El intervalo, ±0,06, no toca el 0: la mejora es real.
- **Regla a mano: −0,71 pb (99 %).**

### Cómo leer el gráfico de la derecha (ampliación: comprar en el bid)
- **La idea:** hasta ahora, cada compra **cruza el spread** (compra al ask). La alternativa es una **orden limitada**:
  dejar la orden en el bid y esperar a que un vendedor venga a nosotros. Si se ejecuta, se ahorra el spread (3,3 pb
  por tick).
- **La regla:**
  - **spread de 2 ticks:** la orden va al **punto medio** (1 tick por encima del bid);
  - **spread de 1 tick:** va al **bid**, salvo que **domine el bid** (desequilibrio > 0, el precio va a subir), y
    entonces se cruza;
  - **si no se ejecuta antes de la siguiente compra del plan** (~50 s), se cruza al ask. La orden siempre se completa.
- **Cada algoritmo tiene dos barras:**
  - **gris:** cruzando el spread, como en la tabla;
  - **azul:** con la orden en el bid.
- **Línea negra vertical sobre la barra azul:** rango entre el supuesto **optimista** (abajo) y el **estricto** (arriba).
  - No sabemos con certeza en qué puesto de la cola de compradores estaríamos, así que se calcula con tres supuestos:
    - **estricto:** solo nos ejecutan si alguien vende por debajo de nuestro precio;
    - **base:** la barra azul;
    - **optimista:** somos los primeros de la cola.

| Algoritmo | Cruzando | Orden en el bid (base) | Rango optimista – estricto |
|---|---|---|---|
| TWAP | 1,72 pb | **1,00 pb** | 0,83 – 1,46 |
| Redondeo (TWAP que redondea al plan) | 1,75 | 1,01 | 0,84 – 1,47 |
| DDQN ej. 2 | 1,74 | 1,03 | 0,87 – 1,46 |
| Regla a mano | 1,00 | **0,81** (lo más barato) | 0,76 – 0,92 |
| DDQN ej. 4 | 1,43 | 1,00 | 0,83 – 1,33 |

- **Incluso con el supuesto estricto, todas las barras azules quedan por debajo de las grises.**
- **No hay entrenamiento nuevo:**
  - los mismos agentes deciden **cuándo** comprar, en los mismos 150 episodios;
  - solo cambia **cómo** se ejecuta cada compra;
  - así la diferencia se debe solo a la forma de ejecutar.
- **Para saber si nos habrían ejecutado** se usan dos ficheros del taller que no se habían usado: el libro de 3 niveles
  y todas las operaciones del mercado con su lado (comprador o vendedor). Solo cubren 2019.
- **En abril de 2019**, días que no ha usado ningún ejercicio, el TWAP baja de 2,30 a 1,58 pb.

> **Qué decir (≈50 s)**
> "En test, días de 2019 que no se usaron para nada, el agente paga 1,43 puntos básicos frente a 1,72 del TWAP: un
> 17 % menos, y mejora en el 79 % de las órdenes, casi sin alejarse del plan. Pero una regla escrita a mano con la
> misma información ahorra más del doble. El valor está en saber qué mirar del libro, más que en el algoritmo.
> Probamos también una ampliación: en lugar de cruzar el spread, dejar la orden en el bid y esperar a que alguien nos
> venda. No es un entrenamiento nuevo: los mismos agentes deciden cuándo comprar en los mismos 150 episodios, y solo
> cambia cómo se ejecuta cada compra. El TWAP pasa de 1,72 a 1,00 puntos básicos, más del doble de lo que ahorra el
> agente, y se mantiene en abril y con el supuesto más estricto. La clave es no ponerse en el bid cuando el libro
> empuja al alza, porque esas órdenes casi no se ejecutan. Con esta ejecución, todos los algoritmos acaban en torno a
> 1 punto básico: cómo se compra pesa más que cuándo."

### Puntos clave
1. **El agente aprende a usar el libro:** −17 % de slippage (−0,29 pb, fiable), casi sin alejarse del plan.
2. **Una regla sencilla consigue más.** "No todo tiene que ser IA": el valor está en la información.
3. **Cómo se ejecuta cada compra pesa más que cuándo.** Esperar en el bid ahorra ~0,7 pb al TWAP. Es robusto: mismos
   episodios, abril y los tres supuestos.
4. **La condición del desequilibrio es imprescindible.** Sin ella, con el supuesto estricto, la orden en el bid sale
   más cara que cruzar.

### Preguntas probables
- **"¿Por qué la regla gana al agente?"** Porque la información útil es poca y simple (spread y desequilibrio), y una
  regla la usa sin ruido de aprendizaje. El agente tiene que descubrirla por prueba y error con recompensas ruidosas.
- **"¿Por qué 2 órdenes incompletas?"** El agente las deja a medias en casos raros. En producción se añadiría una regla
  fija: "si quedan tantos títulos como pasos, compra", la que ya tiene la regla escrita a mano.
- **"¿Por qué no reentrenasteis con la orden en el bid?"**
  - La regla de ejecución no tiene nada que aprender.
  - Así se aísla su efecto: mismas decisiones, mismos episodios.
  - Las operaciones solo existen para 2019, así que habría que rehacer las particiones de datos.
  - Queda como siguiente paso: un agente que elija entre cruzar y esperar en el bid.
- **"¿Cómo sabéis que la orden se habría ejecutado?"**
  - Con las operaciones reales: si alguien vende a nuestro precio o por debajo, se ejecuta.
  - Lo incierto es nuestro puesto en la cola, y por eso hay tres supuestos. La conclusión se mantiene en los tres.
- **"¿Hay algún coste?"** Seguir el plan algo peor, porque algunas compras llegan hasta ~50 s más tarde: la distancia
  al plan sube a ~0,9–1,1 pp.
- **"¿Qué es un DDQN?"** (por si acaso, en 20 s) "Una red neuronal que, para cada situación, estima cuánto vale
  esperar y cuánto vale comprar, contando lo que pasará hasta el final de la orden, y elige lo que más vale. Aprende
  jugando miles de órdenes. Lo de 'Double' es un truco para que no sea demasiado optimista: una red elige la acción
  y otra la valora."
