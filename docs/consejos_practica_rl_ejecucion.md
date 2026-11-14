# Consejos del profesor para la práctica de RL (algoritmo de ejecución)

**Fuentes:** apuntes de clase del 6/11 (*RL en la práctica: diseño de componentes*) y del 7/11 (*RL aplicado a mercados: inversión y ejecución*, sección "La práctica"), más el enunciado `ejercicios_taller_rl.docx`. Los apuntes son un resumen de la clase, no una transcripción literal. Lo que viene del enunciado y no de la clase está señalado.

**Fecha clave:** exposición el **día 18** (10–15 min por grupo, sin diapositivas).

---

## 0. Lo más importante, en pocas líneas

1. **Justificar cada decisión.** Estado, step, acciones, recompensa, γ, ε, α, buffer y entorno interactúan entre sí; no valen decisiones arbitrarias. En la evaluación pesan más la exposición y la motivación que los resultados.
2. **Empezar simple**, incluso sobreajustando a un solo día y un solo activo, para comprobar que el diseño funciona. Escalar después.
3. **Acotar el problema.** En la práctica, el agente solo decide *cuándo* ejecutar (hijas de un título, siempre agresivas).
4. **Recompensas factibles:** locales y relativas al benchmark. El VWAP global no es aprendible.
5. **Evaluar sin exploración** y mirar el comportamiento (gráficos), no solo la curva de recompensas.
6. **Estabilidad por encima de todo:** varias semillas, checkpoints, simplificar.

---

## 1. Qué se evalúa y cómo

**Reparto de la práctica (clase 7/11):**

| Bloque | Puntos | Qué es |
|---|---|---|
| Ejercicio 1 | 3,5 | Completar el notebook de ejecución y comprobar que funciona hasta el final |
| Ejercicio 2 | 3,5 | Modificar las recompensas para replicar el comportamiento de un TWAP |
| Ejercicio 3 | 1,5 | Ajustar ε según otro criterio que no sea el número de episodios |
| Ejercicio 4 | 1,5 | Libertad para aplicar otro conocimiento del máster (opcional) |

**Criterios (enunciado y clase):**
- Se valoran principalmente la **exposición** y la **motivación**. El código debe respaldar lo expuesto y puede ajustar la nota.
- "No hay una solución única": lo importante es demostrar que se entiende lo que se hace.
- Valen soluciones sin buenos resultados si el razonamiento y los pasos son correctos. El profesor lo dijo expresamente para la Idea A del ejercicio 4: pueden hacer falta más y mejores datos.
- Al presentar, conviene separar la parte de IA (¿ha aprendido?, validación) de la parte financiera (¿funciona?). Un modelo puede perder dinero y superar al benchmark, o ganar mucho y limitarse a replicarlo.

---

## 2. Filosofía general de diseño

- **Todos los componentes interactúan** (el step condiciona las acciones, γ depende del step y la recompensa, etc.). Pequeños cambios dan comportamientos muy distintos.
- **Para cada elección debe haber justificación** (por qué ε-greedy, por qué ese buffer, por qué ese γ), con sus pros y contras. Es lo que se valora en entrevistas, en el TFM y en el taller.
- **Cuanto más simple, mejor.** Añadir complejidad añade inestabilidad. Hay que partir de problemas mínimos y escalar progresivamente (el "triciclo").
- **La estabilidad viene de simplificar:** acotar características, acciones y todo lo posible.
- **Las ideas propias son bienvenidas.** Cada caso de uso es muy específico y lo que funciona en uno puede fallar en otro.
- **No todo tiene que ser IA.** Donde convenga se pueden programar reglas deterministas, y se pueden combinar subsistemas (supervisado + RL + reglas).
- **El RL es difícil de afinar:** los entrenamientos son aleatorios e inestables. De varias configuraciones aparentemente correctas solo algunas funcionan. Hay que ir "girando la manivela" con ensayo y error. El grid search sistemático es inviable aquí.
- **Los grandes escollos** son las recompensas, la exploración, la inestabilidad y la construcción del entorno.

---

## 3. Construcción del entorno

**API estándar (Gymnasium):**
```python
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)
```

- **`terminated`:** final natural del episodio (aquí, volumen completado).
- **`truncated`:** final forzado por una regla (aquí, fin del tiempo). Hay que definir la lógica de ambos, y si al truncar se da o no recompensa (por ejemplo, penalizar). Si no se corta un episodio atascado, el buffer se llena de experiencias inútiles.
- **`reset`:**
  - El estado inicial **no tiene por qué ser siempre el mismo**: variar activo, día y hora de inicio.
  - Debe **limpiar** todos los registros internos y **precomputar o cargar** lo necesario para la partida. Por ejemplo, el VWAP de mercado del periodo, posible porque el agente no impacta en el mercado.
  - Devuelve la primera observación (tiempo restante y volumen restante).
- **`step`:** es la función más importante. Recibe la acción, calcula la recompensa, avanza una posición, comprueba la parada y devuelve nuevo estado, recompensa, fin de episodio e info. Calcular el VWAP parcial es opcional, porque las recompensas no tienen por qué depender del rendimiento.
- **Eficiencia:** el entorno debe ser muy eficiente, porque se invoca millones de veces.
  - Pandas vale para pruebas y para esta práctica por sencillez.
  - Si se vuelve lento, usar arrays de NumPy o diccionarios (diferencias de un orden de magnitud). Medir con `%timeit`.
  - No optimizar si el problema es sencillo.
- **Trabajar de lo simple a lo complejo:**
  1. **Sobreajustar a propósito:** un día y un activo. Si ni así funciona, hay un fallo de diseño (estado, recompensa o configuración).
  2. Añadir variabilidad (dos días, uno alcista y uno bajista; varios activos).
  3. Puntos de inicio intermedios y escenarios de estrés.
- **El notebook:** es un entorno con huecos y un laboratorio con las funciones en orden lógico. Se trabajan paso a paso y se copian a la clase añadiendo `self`.
- **Se puede reescribir el notebook entero** siempre que se use la parametría indicada.

---

## 4. Datos y supuestos de la práctica

- **Activos:** Repsol y Santander; basta con uno. Las dos versiones de los pickle (antiguas y nuevas) son iguales salvo por compatibilidad con pandas.
- **Partición:** unos 60 días hábiles de 2018 para entrenamiento, los primeros 30 de 2019 para validación y los días 30 a 60 de 2019 para test. Pueden juntarse.
- **Formato:** diccionario por días, con fotos cada 5 s de 13:00 a 17:25. Cada foto incluye precio y volumen de la mejor compra y venta, último precio, volumen acumulado de la sesión y día. Hay dos ficheros opcionales: libro de órdenes de 3–4 niveles y ejecuciones con su nivel de agresión.
- **Supuestos:**
  - Hijas de **un título**, impacto cero y costes de transacción cero.
  - Episodios de 90 min a 2 h. Con 12 steps por minuto, el episodio debe tener **entre 400 y 600 steps** (modificable).
  - **Volumen a ejecutar = flexibilidad del agente.** Con 720 steps y 720 títulos debe ejecutar en todos; con 360 ejecuta uno de cada dos; con un ratio en torno al 10 % salen unos 65 títulos (unas 65 barras de ejecución en el gráfico final). Las órdenes de ~400 títulos que menciona la clase son otro ejemplo.
  - *Lookback* de unos 60 steps previos para características móviles.
- **Algoritmo:** está planteado para Double DQN, pero vale cualquiera, incluido Q-learning tabular, **respetando la parametría indicada**. Basta con PyTorch y NumPy (no hace falta Docker). En el enunciado se permite PyTorch en vez de TensorFlow.
- **Variables principales del entorno:** número de steps, volumen a ejecutar (50–60), diccionario de acciones (comprar o mantener), número de características (2: tiempo y volumen), DataFrame del episodio y del episodio completo, VWAP de mercado, títulos ejecutados por el mercado en cada intervalo, posición actual, lo ejecutado e históricos de recompensas y acciones.

**Precio de ejecución (importante):** con fotos cada 5 s no se sabe a qué precio se ejecuta entre fotos. El código calcula dos precios:
- Uno **sencillo y sesgado**: el precio de la foto, con latencia cero.
- Otro **más realista**, que hay que construir. Opciones del profesor:
  - El precio medio de los precios medios entre fotos consecutivas, asumiendo que las operaciones se reparten entre ambos lados.
  - Una interpolación con una latencia supuesta (por ejemplo, 2 s).

Hacer este tipo de supuestos es parte del modelado: sacar el máximo provecho de las fotos.

---

## 5. Estado (características)

- **Pregunta guía:** *¿qué necesitaría un humano (un broker) para resolver este problema?* El agente es una externalización de uno mismo. Conviene sentarse con el broker y preguntarle qué mira.
- **No añadir variables "por meterle más cosas".** Todas deben justificarse. Demasiada información complica el problema por dimensionalidad; muy poca impide converger (CartPole: quitar una de las cuatro variables y no converge).
- **Markov:** el estado debe contener toda la información necesaria para decidir. Meter información del pasado *dentro* del vector actual no rompe Markov.
- **Normalizar cada característica según por qué es relevante**, para que valga igual en cualquier activo u orden:
  - **Tamaño de la orden:** como % del volumen del mercado.
  - **Volumen restante:** como fracción de la orden inicial.
  - **Tiempo restante:** también en %.
  - **Relación tiempo/volumen restantes:** la característica clave. Si queda un 30 % del tiempo y un 50 % del volumen, hay que acelerar.
  - **Liquidez:** por ejemplo, si la primera posición supera o no el tamaño de la hija.
- **Variables privadas** (volumen y tiempo restantes) **frente a externas** (liquidez, frecuencia de trades, spread, rendimientos a corto plazo).
- **Información "masticada" con conocimiento de negocio** es casi condición necesaria. Un subsistema supervisado puede aportar características, como la probabilidad de ejecución de una orden pasiva.
- **Para replicar el TWAP** bastan tiempo y volumen restantes (el estado base de la práctica).
- Si ampliáis el estado (Idea A), hacedlo con criterio: spread, probabilidad de ejecución, tendencia reciente, etc.

---

## 6. Step y acciones

- **Step:** el periodo en el que el agente debe recibir información nueva. Puede ser temporal, por eventos o combinado. La resolución de decisión no tiene por qué coincidir con la del simulador. Conviene probar primero a baja resolución para iterar rápido y refinar después.
- **Acciones: cuantas menos, mejor** (comprar o mantener en la práctica; "el triciclo"). Más acciones introducen inestabilidad y ruido.
- **Acotar el problema es "posiblemente el punto más importante de la sesión".** El TWAP tiene tres dimensiones (momento, tamaño, tipo de orden), demasiadas para un solo algoritmo. La práctica cubre **solo el momento temporal** (hijas siempre agresivas y de un título). Aislar problemas y tratarlos por separado es lo que hace que tengan solución.
- Lo que sea determinista, **se programa como regla** y no se deja al agente.

---

## 7. Recompensas

**Principios generales:**
- Primero **aterrizar el objetivo**: concreto (expresable en fórmula) y **factible** (alineado con el objetivo y predecible a partir de las características).
- **Validar que la recompensa apunta al objetivo:** revisar gráficos y comparar episodios buenos y malos. Cuando suben las recompensas, ¿mejora de verdad lo que queremos?
- **Magnitud:** las redes funcionan mejor con recompensas pequeñas (del orden de ±1 frente a ±100).
- **Sparse vs shaping:**
  - Una sola recompensa final es limpia pero difícil de aprender y puede llevar a soluciones no deseadas.
  - La recompensa en cada paso guía, pero puede crear mínimos locales.
  - La preferencia es **cuanto más sencillo, mejor**.
- **Ponderación de subobjetivos:** es crítica. Hay que **registrar cuánta recompensa recibe el agente por cada criterio** y calibrar según el comportamiento observado.
- **Signo e interacción con γ:** la penalización por paso ya mete urgencia y puede evitar necesitar γ. Una recompensa final positiva con γ muy agresivo se diluye. Conviene la opción que dé más señal consistente y menos ruido.
- **Ejecutar varias semillas:** ligeras modificaciones, o la misma configuración, dan entrenamientos distintos.

**Específico de ejecución:**
- **VWAP global como recompensa: no es factible.** Predecirlo exigiría anticipar el precio *y* dónde se concentrará el volumen. La recompensa está alineada con el objetivo, pero el agente no puede extraer relaciones entre sus características y ella, así que no aprende.
- **Opciones válidas:**
  - **VWAP local:** si en cada tramo se hace mejor que el mercado.
  - **Frente al benchmark:** comparar cada acción con la que habría tomado el TWAP clásico. Es lo más local y aprendible. Ejemplo de clase: el TWAP compraría agresivo a 7,10 y el agente pone una limitada a 7,08. Si se ejecuta, +2 céntimos; si no se ejecuta y debe lanzar una agresiva a 7,13, −3.
  - **Términos adicionales:** penalizar dejar volumen sin ejecutar (o premiar ejecutarlo todo) y penalizar desviarse demasiado de un plan TWAP típico. Esto último tiene dos ventajas: los clientes confían en un algoritmo parecido al TWAP y facilita calibrar el simulador.
- **Calibración delicada** (errores típicos):
  - Mucho peso a ejecutar todo: el agente ejecuta todo al principio.
  - Mucho peso al retorno: se queda esperando un buen precio y deja volumen pendiente.
  - Hay que vigilar cada dimensión con gráficos de comportamiento.
- **Ejercicio 2 (replicar TWAP):**
  - Un TWAP es una regla de unos pocos `if` con tiempo y volumen restantes. Si se va por delante del plan, no se ejecuta; si se va igual o por detrás, se lanza una hija. El volumen acumulado sigue la diagonal.
  - Con escenarios finitos, un Q-learning tabular basta (estados "volumen por encima del tiempo" o "igual o por debajo" × acciones ejecutar o no: una matriz 2×2).
  - Se pide llegar a ese comportamiento **mediante recompensas**, no programando la regla.

---

## 8. Factor de descuento γ

- No existe "γ alto" o "bajo" en abstracto. Depende del **horizonte** que deben considerar las acciones y de la **longitud del episodio en steps**.
- **Método:** decidir cuánto peso debe conservar una recompensa a N steps y despejar: γ = (peso deseado)^(1/N).
- Orden de magnitud: 0,95^50 ≈ 0,077; 0,95^100 ≈ 0,006. Valores que parecen altos no lo son. Con episodios de 400–600 steps, γ=0,95 hace irrelevante casi todo el futuro.
- Si el **episodio tiene longitud fija conocida** y no hay urgencia, **γ=1** es razonable y evita complicar el aprendizaje.
- Si γ está mal calibrado, el agente tiende a concentrar su actividad al principio (o al final) del episodio.
- Si la recompensa por paso ya mete urgencia, puede no hacer falta γ.
- Ajustar γ (y justificarlo) es parte explícita del Ejercicio 2, segunda parte. En el Ejercicio 1 no hace falta justificar la parametría.

---

## 9. Exploración y ε (Ejercicio 3)

El enunciado pide que ε **no dependa del número de episodios** y que se reduzca conforme el agente mejore. Lo importante es responder a dos preguntas: *¿cómo determinamos que el algoritmo ha mejorado?* y *¿cómo trasladamos esa mejora a ε?*

**Qué dijo el profesor:**
- La estrategia clásica es empezar con ε=1 y bajarlo. Hacerlo **según un plan fijo (geométrico, N episodios) es arbitrario:** puede bajar demasiado pronto o tarde.
- **"Mejorar" significa dos cosas:**
  - Mejorar resultados (suma de recompensas descontadas).
  - **Conocer mejor el espacio** (estados visitados, acciones probadas), aunque los resultados todavía no despeguen.
- **Procedimiento sugerido:**
  1. **Pausar periódicamente la exploración y evaluar la política** en varios episodios (no en uno, por el componente aleatorio).
  2. Si mejora hacia unos objetivos numéricos definidos, **reducir ε**; si no, mantenerlo alto.
  3. Poner un **límite temporal** para no dejarlo correr indefinidamente.
  4. **Guardar checkpoints:** si el rendimiento empeora, volver a un punto anterior o incluso volver a subir la exploración.
- No hace falta llegar a ε=0. Dejar de explorar es dejar de aprender.
- Referencia para saber cuánto mejorar: el benchmark (aquí, el TWAP clásico).
- Variantes: la exploración puede ser **condicionada al estado** (menos donde ya se conoce, más en zonas poco visitadas) y cambiar incluso dentro de un episodio. ε-greedy no explora activamente.
- **La duración del entrenamiento debería estar condicionada a la evolución del aprendizaje** (enunciado); para el ejercicio se puede mantener un número fijo de episodios.
- **Una exploración excesiva y sin dirección también es mala:** la red se sobreajusta a experiencias malas.

---

## 10. Entrenamiento, buffer y red objetivo

**Orden básico (DQN):** inicializar pesos → por episodio: generar experiencia (S, a, r, S') y guardarla en el buffer → muestrear minibatch del buffer y entrenar → repetir hasta fin por episodios o convergencia.

**Replay buffer:**
- Equilibrio entre **independencia** (buffer grande) y **actualidad** (buffer pequeño). Es una cola FIFO (`deque`).
- **Pensar el tamaño en partidas, no en experiencias:** unas **100 partidas** como regla general (en Atari, 1 M de experiencias ≈ 100 partidas). Si hay situaciones relevantes poco frecuentes, hacen falta más.
- Traducción a experiencias: sesiones × momentos de decisión por sesión.
- **Rellenarlo parcialmente antes de entrenar** (experiencias aleatorias, históricas o de un TWAP real). No hace falta llenarlo entero (20–30 partidas bastan si es ruido).
- **Riesgo:** si se llena solo con TWAP clásico, la red se ajusta a ese comportamiento y no sale de él. Conviene diversificar.
- **Variantes:** muestreo uniforme, priorizado (por error), o *combined experience replay* (63 uniformes + la última; robusto al tamaño del buffer). El tamaño también puede ser dinámico.

**Red objetivo y Double DQN:**
- Con una sola red, esta elige y evalúa la acción: es juez y parte e infla los valores.
- La **red objetivo** (copia que se refresca cada cierto tiempo) estabiliza. **Double DQN** reduce la sobreestimación.
- No hay un algoritmo mejor que otro. En otras diez ejecuciones el orden podría invertirse por la inestabilidad.

**Tasa de aprendizaje α:**
- α grande sobrerreacciona a eventos puntuales; α pequeño ignora descubrimientos.
- Actúa como una media exponencial, útil en entornos no estacionarios.

**Qué justificar:** gamma, tamaño del buffer, número de episodios… Lo pide explícitamente el enunciado en el Ejercicio 2, segunda parte.

---

## 11. Estabilidad, evaluación y comportamiento

- **En RL la preocupación es la estabilidad** (como el sobreajuste en supervisado). Todo el diseño debe orientarse a ella.
- **Evaluar sin exploración.** La curva de recompensas con ε alto refleja la exploración, no el aprendizaje. En el ejemplo de CliffWalking, la política greedy estaba aprendida hacia el episodio 30 y la curva sugería el 150.
- **Evaluar en varios episodios,** no en uno, y **repetir con distintas semillas**.
- **Checkpoints y callbacks** para no perder un buen entrenamiento y recuperarlo (olvido catastrófico).
- **No interpretar el error como en supervisado:**
  - En RL el error informa de la *novedad* de los estados y acciones.
  - Un pico puede ser algo bueno.
  - Un error muy bajo y sin picos puede significar que el agente dejó de explorar y está atascado.
- **Mirar el comportamiento, no solo las recompensas.** Recompensa alta no basta: hay que ver *cómo* llega.
  - Comparar episodios buenos y malos.
  - Revisar gráficos del volumen acumulado frente a la diagonal del TWAP.
  - Revisar en qué momentos ejecuta y en cuáles no.
- **Para el Ejercicio 2:** el enunciado dice que basta con enseñar algunas imágenes correctas en entrenamiento, sin validación formal (hay un ejemplo en `images/twap_model/twap_reproduction_dqn.png`). Pero debe funcionar para distintos días, momentos, duraciones y tamaños de orden CARE.
- **Orden CARE alineada con las hijas** (enunciado): por ejemplo, con 400 steps, una orden de 40 títulos implica ejecutar 1 de cada 10 steps.

---

## 12. Ejercicio 4 (opcional): ideas dadas

Del enunciado y de la clase:
- **Idea A:** modificar la recompensa del TWAP para mejorar la **media del VWAP slippage** o reducir su **dispersión**. Requiere ampliar el estado con libro de órdenes y/o tendencia. No se piden buenos resultados, pero sí razonamiento correcto.
- **Idea B:**
  - Penalizar dejar volumen pendiente.
  - Consumir aproximadamente el **80–95 % del tiempo** (dejar margen sin apurar, pero llegar hasta el final). Esto obliga a calibrar un factor extremo, como es terminar en un momento concreto.
  - Requiere calibrar bien las recompensas para que los resultados sean estables.
- **Idea C:** condiciones de parada del entrenamiento según el aprendizaje, y guardar y recuperar pesos periódicamente.
- **Libre:** cualquier idea vista en clase (exploración, buffer dinámico…), explicando con detalle la mejora y la lógica seguida.
- **Variantes de comportamiento** como en el TFM que mostró el profesor:
  - Conservador: se desvía poco del plan; se puede imponer por recompensas o por reglas deterministas.
  - Moderado y agresivo: más libertad, con momentos sin ejecutar y otros con mucho volumen. El agresivo da mejores precios pero es menos realista con órdenes grandes, porque barre el libro.
- Aviso del profesor: con supuestos de órdenes pequeñas los resultados son creíbles; al añadir costes de transacción las ganancias del TWAP mejorado pueden desaparecer.

---

## 13. Entrega y presentación

- **Exposición el día 18**, de 10–15 min por grupo, **sin necesidad de diapositivas**.
- Un representante comunica por correo el nombre del grupo y la preferencia horaria. Los turnos se publican en OneDrive.
- **Enunciado:**
  - Entregar un **notebook ejecutado** con la resolución y la motivación.
  - **Especificar los bloques modificados** y explicar la lógica seguida.
  - Opcionalmente, una **memoria breve** con las decisiones tomadas.
  - Se pueden usar archivos `.py` auxiliares.
  - Se puede hacer una copia del notebook por ejercicio o todo en uno.
- **Qué debe quedar claro al exponer:**
  - Qué problema se resuelve y qué dimensión se acota.
  - Qué estado, acciones y recompensa se eligieron y por qué.
  - Cómo se calibraron γ, buffer y ε.
  - Cómo se sabe que el agente mejoró.
  - Qué no funcionó.

---

## 14. Errores a evitar (resumen de avisos del profesor)

- Añadir características sin justificar.
- Fijar parámetros sin razonarlos ("porque sí").
- Leer la curva de entrenamiento con ε alto como si fuera aprendizaje.
- Dar demasiado peso a "ejecutar todo" (acabará ejecutando al principio) o al precio (se quedará esperando).
- Llenar el buffer solo con TWAP clásico y no ver nada más.
- Quedarse con una sola semilla o un solo día.
- Abarcar demasiadas dimensiones a la vez (momento, tamaño y tipo de orden).
- Usar el VWAP global como recompensa.
- Confiar solo en la recompensa sin mirar los gráficos de comportamiento.
- Hacer ε dependiente del número de episodios (Ejercicio 3).
- Fiarse de un simulador no calibrado para comportamientos agresivos.

---

## 15. Checklist para el grupo

**Ejercicio 1**
- [ ] El notebook entrena y ejecuta de principio a fin.
- [ ] Entorno completo: `reset`, `step`, estado, acciones, recompensa, `terminated` y `truncated`.
- [ ] Orden de entrenamiento correcto (buffer relleno antes de aprender, minibatch aleatorio, red objetivo).
- [ ] Precio de ejecución más realista construido y justificado.
- [ ] Bloques modificados marcados y decisiones documentadas.

**Ejercicio 2**
- [ ] Estado explicado (tiempo y volumen restantes, ratio).
- [ ] Recompensa que replica el TWAP, con gráficos (volumen acumulado frente a la diagonal).
- [ ] Probado con distintos días, momentos, duraciones y tamaños de orden.
- [ ] γ, buffer y episodios ajustados y justificados.

**Ejercicio 3**
- [ ] ε ligado a una medida de mejora (resultados y/o conocimiento del espacio), no a los episodios.
- [ ] Evaluación periódica sin exploración, en varios episodios.
- [ ] Límite temporal y checkpoints.

**Ejercicio 4 (opcional)**
- [ ] Idea elegida, con razonamiento y comparación frente a la base (media y dispersión).

**Presentación**
- [ ] Correo con nombre del grupo y preferencia horaria.
- [ ] Guion de 10–15 min centrado en motivación y decisiones.
- [ ] Notebook ejecutado listo.
