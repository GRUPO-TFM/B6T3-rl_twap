# Metodología de los ejercicios 1 y 4: chuleta para presentar

Cada apartado tiene tres partes: **qué hicimos**, **por qué** y **una frase para decirlo**.

---

## 1. ¿Cómo planteamos el entrenamiento?

**El bucle.** Es el mismo en los dos ejercicios, y es el del taller:
1. **Empieza una orden** (un episodio).
2. **En cada paso de 5 s:**
   - el agente mira el estado y elige una acción: **esperar** o **comprar 1 título** al ask;
   - el entorno ejecuta la acción y le devuelve una **recompensa**;
   - la experiencia se guarda en la memoria (*buffer*).
3. **Cada 8 pasos,** la red aprende con un lote de **32 experiencias** sacadas al azar de la memoria (un único ajuste con el error medio).
4. **Cada 80 pasos,** se copia la red en la **red objetivo**, la que da los valores de referencia y estabiliza el aprendizaje.
5. **Al terminar cada orden,** baja un poco ε, la exploración.

**El algoritmo.**
- **Double DQN:** la red recibe el estado → 2 capas de 64 neuronas → 2 salidas: el valor de esperar y el de comprar.
- **Ajuste:** optimizador Adam, tasa de aprendizaje α = 10⁻³.
- **Es la misma red en los dos ejercicios;** solo cambia el número de entradas.

**Los datos, sin mirar el futuro:**

| Conjunto | Días | Uso |
|---|---|---|
| Train | 60 días de 2018 | Entrenar |
| Validación | 30 días, ene–feb 2019 | Elegir hiperparámetros y el mejor checkpoint |
| Test | 30 días, feb–mar 2019 | Solo el resultado final |

**Cómo decidimos:**
- **Cada decisión se toma en validación y con varias semillas:** 2 en la rejilla del ejercicio 1 y 3 en el ejercicio 4. Si una diferencia es menor que la variación entre semillas, no cuenta.
- **Al evaluar no hay exploración (ε = 0),** y todas las políticas se miden en las **mismas órdenes** (semillas fijas), comparando orden a orden.

| | Ejercicio 1 | Ejercicio 4 |
|---|---|---|
| Episodios de entrenamiento | **400** | **300** |
| Particularidad | Rejilla de 24 configuraciones × 2 semillas | Cada 20 episodios se evalúa en 20 órdenes de validación y se guarda **la mejor red** (*checkpoint*) |

> **Para decirlo:** "Entrenamos un Double DQN con el bucle del taller: en cada paso de 5 segundos el agente decide si
> compra o espera, guarda la experiencia y cada 8 pasos aprende de 32 experiencias de su memoria. Entrenamos con 2018,
> elegimos con enero y febrero de 2019 y reservamos el test para el resultado final."

---

## 2. ¿Qué es un episodio?

**Una orden CARE completa**, generada al azar:
- **Día:** al azar entre los 60 de train.
- **Hora de inicio:** al azar dentro de la sesión (13:00–17:25).
- **Duración:** N entre **400 y 600 pasos** de 5 s, es decir, 33–50 minutos, unos 40 de media.
- **Tamaño:** V = entre el 7,5 % y el 12,5 % de N, es decir, **30–75 títulos**. El plan TWAP compra 1 título cada 8–13 pasos.

**Cómo termina:**
- **Cuando se completa la orden.** Si es antes de tiempo, en el ejercicio 4 se cobran los pasos que faltan, para que acabar antes no sea una forma de escapar del plan.
- **Cuando se acaba el tiempo.** Lo pendiente se compra de golpe al último ask y se aplica una multa:
  - ejercicio 1: **50 pb × fracción pendiente**;
  - ejercicio 4: **10 × pp pendientes**.

**Por qué así:** si el día, la hora, la duración y el tamaño son aleatorios, el agente no puede memorizar una orden concreta. Tiene que aprender una política que sirva para cualquiera.

> **Para decirlo:** "Cada episodio es una orden de entre 30 y 75 títulos a comprar en unos 40 minutos, en un día y una
> hora al azar de 2018. Así el agente aprende a ejecutar cualquier orden, no una concreta."

---

## 3. ¿Cuáles son los estados?

| Variable | Qué es | Valores | Ej. 1 | Ej. 4 |
|---|---|---|---|---|
| **τ** (tau) | Tiempo restante, en fracción del plazo | de 1 a 0 | ✔ | ✔ |
| **ν** (ni) | Volumen restante, en fracción de la orden | de 1 a 0 | ✔ | ✔ |
| **Spread** | Hueco entre ask y bid | 0 = 1 tick · 0,5 = 2 ticks · 1 = 3 o más | — | ✔ |
| **Desequilibrio** | (títulos en el bid − títulos en el ask) / suma | de −1 a +1 | — | ✔ |

**Por qué estas:**
- **τ y ν** bastan para seguir un calendario. Están en fracciones, así que valen igual para cualquier orden.
- **Spread y desequilibrio:** antes de entrenar comprobamos, con los datos de train, que son las variables del libro que **anticipan el ask de los próximos 50 s**. La tendencia del último minuto no anticipaba nada (correlación 0,008) y no entró.

**Por qué no otras:**
- Probamos **volatilidad** y **flujo de órdenes**. El agente paga algo menos, pero se aleja más del plan: cae sobre la curva de λ y no aprende nada nuevo.
- El profesor advirtió de no meter variables "por meterle más cosas".

> **Para decirlo:** "En el ejercicio 1 el agente solo ve el tiempo y el volumen que le quedan. En el ejercicio 4 añadimos
> el spread y el desequilibrio del libro, porque son las dos variables que, en los datos, anticipan el precio de los
> próximos 50 segundos."

---

## 4. ¿Cuál es el ε elegido?

**El calendario: cuánto explora.**
- Empieza en **ε = 1** (todo al azar) y baja **en línea recta**, un poco al final de cada orden, hasta un mínimo de **0,05**. Ahí se queda.
- **Ejercicio 1:** de 1 a 0,05 en los primeros **240 de 400** episodios (el 60 %).
- **Ejercicio 4:** de 1 a 0,05 en los primeros **150 de 300** episodios (el 50 %).
- **Al evaluar, ε = 0.**

**La acción al azar: qué hace cuando explora.** Es la decisión que más importó. No tira una moneda: **compra con probabilidad títulos pendientes / pasos restantes**, el ritmo justo para terminar a tiempo. Es una exploración "dirigida": un TWAP con ruido.

**Por qué:**
- **Empezar en 1:** al principio la red no sabe nada, así que todo lo que aprende sale de la exploración.
- **Mínimo de 0,05:** siempre queda algo de exploración para no quedarse atascado.
- **Bajar al final de cada orden y no en cada paso:** todos los pasos de una misma orden tienen la misma mezcla de exploración.
- **Exploración dirigida:** genera calendarios realistas en la memoria (ver el apartado 5).

> **Para decirlo:** "ε empieza en 1 y baja en línea recta hasta 0,05 en la primera mitad del entrenamiento. Lo importante
> es qué hace al explorar: en lugar de tirar una moneda, compra al ritmo justo para terminar la orden, así que explora
> calendarios realistas."

---

## 5. ¿Probamos varios ε o solo uno?

**Probamos varias formas de explorar, y el calendario lo estudió a fondo el ejercicio 3.**

**Ejercicio 1: qué hace al explorar.** Comparamos tres reglas en 300 órdenes de train:

| Regla al explorar | Órdenes completas | Tiempo usado | Problema |
|---|---|---|---|
| Moneda al 50 % | 100 % | 20 % | Compra toda la orden en el primer 20 % del plazo: calendarios irreales |
| Probabilidad fija V/N | 54 % | 94 % | Por azar, deja la mitad de las órdenes sin terminar |
| **Pendientes / pasos restantes** | **100 %** | **98 %** | **Ninguno: la elegida** |

**Ejercicio 3: cuándo explorar.** Lo hizo otro miembro del grupo, con la recompensa del ejercicio 2. Comparó:
- **calendarios fijos:** bajar ε en el 10 %, en el 50 % o en el 100 % del entrenamiento;
- **un ε guiado por el aprendizaje:** baja según lo que mejora la política.

**Resultado:** con exploración dirigida, **todos los calendarios dan el mismo agente**. Por eso en el ejercicio 4 mantuvimos el calendario lineal sencillo.

**Lo que no ajustamos:** la duración exacta de la bajada (60 % en el ejercicio 1, 50 % en el 4) no se optimizó. El ejercicio 3 mostró que no cambia el resultado.

> **Para decirlo:** "Probamos tres formas de explorar y elegimos la dirigida, que es la que da calendarios realistas. El
> calendario de ε lo estudió el ejercicio 3: con esta exploración, bajarlo más deprisa o más despacio da el mismo
> agente. Importa más cómo se explora que cuándo."

---

## 6. ¿Cuál es el buffer y por qué?

**Qué es:** la memoria de experiencias del agente (situación, acción, recompensa, situación siguiente). Funciona como una cola: cuando está llena, cada experiencia nueva **expulsa la más antigua**. La red no aprende de lo último que ha pasado, sino de **lotes de 32 experiencias al azar** de esa memoria.

| | Ejercicio 1 | Ejercicio 4 |
|---|---|---|
| Tamaño | **100.000 pasos** (≈ 200 órdenes) | **50.000 pasos** (≈ 100 órdenes) |
| Cómo se eligió | Rejilla: 20.000 frente a 100.000 | Barrido del ejercicio 2: 5.000 · 50.000 · 150.000 |

**Por qué un buffer:** los pasos seguidos de una orden se parecen mucho entre sí. Si la red aprendiera solo de ellos, se sobreajustaría a la orden actual y olvidaría las anteriores. Sacar experiencias al azar de muchas órdenes **estabiliza el aprendizaje**.

**Por qué ese tamaño:**
- **El compromiso:** demasiado pequeño, aprende de pocas órdenes y olvida; demasiado grande, aprende de experiencias de cuando el agente era peor.
- **En el ejercicio 2:**
  - con 5.000 sale peor (0,583 pp de distancia al plan);
  - con 50.000 y con 150.000 sale casi igual (0,545 y 0,536 pp);
  - nos quedamos con 50.000.
- **La regla del profesor:** pensar el buffer en órdenes, no en pasos, con unas **100 órdenes** como referencia. 50.000 pasos son justo eso.
- **Cuánto se reutiliza cada experiencia:** se usa unas **4 veces** antes de salir de la memoria (lotes de 32 cada 8 pasos), sea cual sea el tamaño.

> **Para decirlo:** "El buffer es la memoria del agente: guarda las últimas 100 a 200 órdenes, y la red aprende de
> experiencias sacadas al azar de ahí, no solo de la última. Lo dimensionamos en órdenes, como recomendaba el profesor,
> y lo comprobamos: un buffer pequeño sale peor."

---

## 7. ¿Inicializamos el buffer?

**Sí, en los dos ejercicios:** antes de que la red aprenda nada, se llena la memoria con experiencias de **exploración pura (ε = 1)**.

| | Ejercicio 1 | Ejercicio 4 |
|---|---|---|
| Experiencias iniciales | **100.000 pasos**: el buffer entero, ≈ 200 órdenes | **12.500 pasos**: ≈ 25 órdenes |
| Después | La red aprende desde el primer episodio con la memoria llena | La memoria se sigue llenando mientras entrena, hasta 50.000 |

**Por qué:**
- Si la red empezara a aprender con la memoria vacía, sus primeros lotes saldrían de los primeros pasos de **una sola orden**: muy parecidos entre sí y nada representativos.
- Con la memoria inicializada, desde el primer ajuste aprende de órdenes de **días, horas y ritmos de compra variados**.

**Por qué no la misma cantidad en los dos:**
- **Ejercicio 1:** sigue el bucle del taller, que llena el buffer entero antes de aprender.
- **Ejercicio 4:** hereda la configuración del ejercicio 2. Allí se siguió el consejo del profesor: no hace falta llenarlo entero, **20–30 órdenes de experiencias aleatorias bastan**, y el resto se llena con lo que el agente vive mientras aprende. Esas experiencias iniciales son de exploración y no de un TWAP, para no sesgar la red hacia el plan desde el principio.

> **Para decirlo:** "Antes de entrenar llenamos la memoria con órdenes jugadas al azar, para que desde el primer ajuste
> la red aprenda de situaciones variadas y no de los primeros pasos de una sola orden."

---

## 8. ¿Por qué estas decisiones y no otras?

| Decisión | Alternativa que descartamos | Por qué |
|---|---|---|
| Double DQN | DQN simple | El Double evita sobrestimar el valor de las acciones; es el algoritmo del taller |
| Red de 2 × 64 | Más pequeña (4–32 neuronas) | Con 4 ya funciona, pero 64 es la más estable entre semillas |
| 400 / 300 episodios | 800 o 1.200 | No mejoran (ejercicio 1); el agente converge hacia el episodio 150 (ejercicio 2) |
| γ = 0,999 (ej. 1) | 0,95 o 0,99 | Con γ bajo el agente no "ve" la multa del final y deja de comprar (13 de 24 configuraciones) |
| γ = 0,9 (ej. 4) | 0,5 | La recompensa ya castiga en cada paso alejarse del plan; 0,5 era menos fiable |
| Exploración dirigida | Moneda o probabilidad fija | Calendarios irreales u órdenes sin terminar |
| ε lineal | ε guiado por el aprendizaje (ej. 3) | Con exploración dirigida dan el mismo agente; el lineal es más sencillo |
| Buffer de 100 órdenes | 10 o 300 órdenes | Pequeño sale peor; grande no mejora |
| Mejor checkpoint (ej. 4) | Quedarse con la red del último episodio | La política oscila; guardar la mejor en validación evita quedarse con una mala |
| λ = 3 (ej. 4) | 0, 1, 10, 30 | El más oportunista que completa todas las órdenes |
| Lotes de 32 | Otros tamaños | Estándar del taller; no se ajustó |
