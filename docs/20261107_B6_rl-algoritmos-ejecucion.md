# Aprendizaje por Refuerzo aplicado a Mercados: algoritmos de inversión y de ejecución — 07/11/2026

## Índice
1. [Entorno de trabajo: contenedores Docker](#entorno-de-trabajo-contenedores-docker)
2. [Principios de entrenamiento en aprendizaje por refuerzo](#principios-de-entrenamiento-en-aprendizaje-por-refuerzo)
3. [Entornos simulados, puesta en producción y nuevas tendencias](#entornos-simulados-puesta-en-producción-y-nuevas-tendencias)
4. [Exploración avanzada](#exploración-avanzada)
5. [Algoritmos de inversión con aprendizaje por refuerzo](#algoritmos-de-inversión-con-aprendizaje-por-refuerzo)
6. [Algoritmos de ejecución: fundamentos y benchmarks clásicos](#algoritmos-de-ejecución-fundamentos-y-benchmarks-clásicos)
7. [Diseño de un TWAP mejorado con aprendizaje por refuerzo](#diseño-de-un-twap-mejorado-con-aprendizaje-por-refuerzo)
8. [Cuándo usar aprendizaje por refuerzo frente a otras técnicas](#cuándo-usar-aprendizaje-por-refuerzo-frente-a-otras-técnicas)
9. [La práctica: algoritmo de ejecución con RL](#la-práctica-algoritmo-de-ejecución-con-rl)

---

## Entorno de trabajo: contenedores Docker

Para reproducir el entorno de las prácticas se proporcionan las instrucciones de un *Dockerfile* y la configuración de un *dev container* (mediante la extensión correspondiente del editor). Para ello es necesario tener Docker instalado; en Windows suele activarse además el subsistema de Linux (WSL), que es la configuración por defecto que propone el propio instalador.

Un contenedor, como los contenedores de carga de los barcos, aísla todo lo que necesita una aplicación: el sistema base, la versión de Python, los paquetes, las variables y el resto de dependencias. Funciona como una especie de mini máquina virtual, con la diferencia de que no necesita emular un ordenador completo: solo incluye lo imprescindible para ejecutar la aplicación y reutiliza el resto de recursos del equipo anfitrión.

Sus ventajas principales son dos. En primer lugar, elimina los problemas de dependencias al cambiar de máquina o de versión, porque se garantiza una copia exacta del entorno en todos los equipos. En segundo lugar, constituye un entregable natural: un contenedor se puede desplegar en una plataforma cloud o en un servidor sin tener que trasladar archivos sueltos. Para un notebook sencillo no es necesario, pero para cualquier desarrollo que salga del notebook resulta muy recomendable.

El *Dockerfile* de la práctica parte de una imagen publicada (con una alternativa que instala Python desde cero, en su momento la versión 3.8), instala los *requirements* y configura la ventana virtual de visualización mostrada en la sesión anterior.

> **Síntesis:** Docker encapsula aplicación y dependencias en un entorno aislado, ligero y reproducible. Evita problemas de versiones entre máquinas y facilita el despliegue, aunque no es imprescindible para trabajos limitados a un notebook.

---

## Principios de entrenamiento en aprendizaje por refuerzo

### Eficiencia computacional

Uno de los principios de construcción de entornos es que deben ser muy eficientes. A diferencia del aprendizaje supervisado, donde se parte de un *DataFrame* ya construido con características y etiquetas y la red simplemente aprende a ajustarse a él, en aprendizaje por refuerzo el agente interactúa con el entorno paso a paso: toma una acción, el entorno puede modificar las características y se generan nuevas observaciones. Si cada paso implica acceder y modificar estructuras lentas, el entrenamiento se vuelve inviable.

Para problemas pequeños y pruebas rápidas, *pandas* es perfectamente válido (y es lo que se utiliza en la práctica por sencillez). Para entornos complejos, sin embargo, la forma de acceder a los datos marca diferencias enormes. Al comparar el acceso a un mismo valor almacenado en un *DataFrame* (por posición, con el índice antes o después), en un *array* de NumPy (directamente o vía `.values`) y en un diccionario, se observan diferencias de un orden de magnitud: el acceso por diccionario ronda las decenas de nanosegundos, varias veces más rápido que el resto. Un entrenamiento de una hora puede reducirse a minutos o incluso segundos. Herramientas de medición de tiempos como `%timeit`, que repiten la operación miles o millones de veces para estimar media y desviación, son muy útiles para detectar estos cuellos de botella.

Un ejemplo real es la reconstrucción de un libro de órdenes: procesar las 500.000–600.000 órdenes de un día de un valor como Santander, respetando la prioridad temporal (ante un mismo precio, se ejecuta primero la orden que llegó antes) y la lógica de cruce de compras y ventas. Con *pandas* la reconstrucción de un solo día llevaba entre 20 y 30 minutos; con diccionarios que mantenían el orden de llegada, apenas 2 o 3 segundos. No siempre hace falta optimizar: si el problema es sencillo, se mantiene sencillo (el "triciclo"); cuando la complejidad lo exige, hay que afinar.

### Sobreajuste inicial, evaluación y puntos de control

Al empezar a entrenar se busca deliberadamente la sencillez e incluso el sobreajuste, para comprobar que el sistema es capaz de aprender. Hay tantísimos parámetros, y cada componente tiene detrás decenas de artículos sobre cómo ajustarlo, que es necesario partir de algo mínimo y evolucionar desde ahí.

Durante el entrenamiento hay que evaluar la política periódicamente, como en cualquier otro modelo, y guardar registros y puntos de control (*checkpoints*). Si el modelo sufre *catastrophic forgetting* o simplemente se atasca, se recupera el estado en ese punto, se ajustan los parámetros y se le da otra oportunidad partiendo de lo ya aprendido.

### El sesgo de evaluar con exploración

La evaluación debe hacerse sin el sesgo que introduce la exploración. En el ejemplo de *CliffWalking* con un ε-decay lineal (de 1 a 0,05, acelerado para alcanzar el 5 % hacia el episodio 150 de 300, es decir, una pendiente de $0{,}95/150$ por episodio), la curva de recompensas sugiere que el agente aprende en torno al episodio 150. En realidad, esa curva refleja la exploración: mientras ε es alto, las recompensas son malas porque el agente sigue actuando aleatoriamente. Evaluando la política de forma greedy se observa que el problema, muy sencillo, estaba aprendido hacia el episodio 30. Con una evaluación correcta se habría podido reducir la exploración y terminar el entrenamiento mucho antes.

### El aprendizaje por refuerzo como una pieza del sistema

No todo es inteligencia artificial. Un problema real se compone de muchos pasos, y hay que decidir en cuáles aplicar *machine learning* y de qué tipo: el aprendizaje por refuerzo puede encajar en un punto del proceso y el supervisado en otro. Por ejemplo, un modelo supervisado o de agrupación puede clasificar los activos según su perfil de liquidez para aplicar algoritmos distintos, o estimar la probabilidad de que una orden se ejecute en ciertas condiciones; esas salidas se convierten en características muy útiles para el agente. No todas las características tienen que salir de un modelo ni todas las decisiones de la IA: se pueden programar reglas deterministas donde convenga.

Tampoco hay un algoritmo de RL que predomine. Las necesidades del problema descartan muchos (por ejemplo, exigir acciones continuas elimina la mitad de las opciones), y los algoritmos se pueden combinar libremente. Los llamados *Rainbow* combinan las ideas de varios modelos: igual que existen el *Double DQN* y el *Dueling DQN*, se puede construir un *Dueling Double DQN* que incorpore la filosofía de ambos.

### Conocimiento de negocio, inestabilidad e hiperparámetros

El conocimiento de negocio es fundamental para estructurar bien el problema. Los perfiles mixtos, que combinan visión técnica y financiera, son muy valiosos porque saben qué es realmente importante; en muchas empresas el científico de datos y el experto de negocio están separados y deben entenderse entre sí.

Estos algoritmos son muy inestables: aprenden a partir de la aleatoriedad, y pequeños cambios producen resultados completamente distintos. En problemas complejos, de cada diez configuraciones aparentemente correctas solo unas pocas funcionan, y los entrenamientos son muy largos. Por eso hay que optimizar el código al máximo. La búsqueda de hiperparámetros por fuerza bruta (*grid search*) era ya costosa en supervisado y aquí es aún más inviable; las librerías de búsqueda optimizada tampoco funcionan tan bien, porque las interacciones entre componentes son complejas. Hay que "girar la manivela" manualmente, con mucho ensayo y error, y cuanto más claros estén los conceptos mejor se podrá aterrizar cada decisión.

> **Síntesis:** Los entornos deben ser eficientes (diccionarios y arrays frente a DataFrames cuando la complejidad lo exige). Se empieza simple, buscando incluso sobreajuste, se evalúa sin el sesgo de la exploración y se guardan checkpoints. El RL es una pieza dentro de un sistema que combina supervisado, reglas y conocimiento de negocio, y su inestabilidad obliga a mucho ensayo y error.

---

## Entornos simulados, puesta en producción y nuevas tendencias

Los principales escollos del aprendizaje por refuerzo son la exploración, las recompensas y la inestabilidad, a los que se suma la creación del entorno. Este puede ser real (por ejemplo, millones de personas jugando partidas o evaluando respuestas de un modelo de lenguaje), pero la mayoría de las veces será simulado. Un entorno simulado debe ser realista, lo que es costoso y laborioso, y además debe corresponderse con lo que ocurrirá en producción: igual que no se sabe si un robot entrenado en simulación se comportará bien en la realidad, un agente de inversión o de ejecución entrenado en un mercado simulado puede hacer cosas extrañas en el mercado real.

La puesta en producción siempre debe ser controlada y supervisada, y con RL aún más que con supervisado. En supervisado existen etiquetas y, con una validación *out-of-time* correcta, se tiene una idea razonable del rendimiento esperado; aun así, lo sensato es registrar durante los primeros meses cómo se comporta el sistema frente a lo esperado. En RL los entornos son simulados y las recompensas son solo un *proxy* del objetivo: no ofrecen la imagen completa. Llegar al punto B con buena recompensa no basta; hay que ver cómo se llega, si caminando o "a la pata coja" con riesgo de caer. Por eso se evalúan tanto las recompensas como los comportamientos, y se comprueba que el comportamiento en producción se parece al observado en entrenamiento.

Una línea de investigación reciente, todavía muy verde, son los modelos que generan entornos de forma dinámica a medida que el agente toma decisiones. Permiten entrenar muchísimos más agentes en paralelo en la misma memoria, evitando las ineficiencias del reparto entre CPU (física del entorno) y GPU (renderizado), e incluyen aplicaciones como la generación de mercados sintéticos, que deben tomarse con mucha cautela.

> **Síntesis:** El entorno casi siempre será simulado, y su realismo y correspondencia con la realidad son el gran reto. La producción debe ser supervisada, evaluando no solo recompensas sino comportamientos, porque la recompensa es solo un proxy del objetivo.

---

## Exploración avanzada

La estrategia clásica consiste en empezar con exploración muy alta e ir reduciéndola con el tiempo. Sin embargo, aprender tiene dos dimensiones: mejorar los resultados (la suma de recompensas descontadas) y conocer el espacio de estados (haber visitado muchos estados y tomado muchas acciones en ellos). Lo adecuado es un sistema que configure la exploración en función de esos criterios y no del tiempo: por ejemplo, reducir la exploración cuando las recompensas alcanzan un cierto nivel o se estabilizan. Con espacios de estados infinitos no se puede contar cada estado, pero sí registrar las situaciones que el problema considera relevantes (por ejemplo, haber visto distintos activos en sesiones alcistas y bajistas).

La exploración tampoco tiene que ser constante a lo largo de los episodios, ni siquiera dentro de un mismo episodio. Con la analogía de moverse por Madrid: en una zona muy conocida (la Castellana) se explota el conocimiento actual con poca exploración; al adentrarse en una zona poco visitada (el centro, Sol), el conocimiento es poco fiable y conviene aumentar la exploración y dar más peso a las acciones aleatorias.

La forma de seleccionar acciones al explorar también admite variantes: puede ser totalmente uniforme, o ponderada según la utilidad esperada (asignando a cada acción una probabilidad en función de su valor actual en la tabla Q), o dirigida activamente hacia las acciones que históricamente llevan a zonas desconocidas del espacio. Registrar los estados visitados permite, por ejemplo, construir mapas de calor del espacio explorado. Existen clases enteras dedicadas solo a técnicas de exploración, y se pueden combinar principios de varias de ellas.

En general, cualquier componente admite más complejidad de la que se ve en una primera aproximación: el tamaño del *buffer* de experiencias o el factor de descuento pueden ser dinámicos, igual que la exploración. La experimentación sobre cada componente es un terreno abierto a la creatividad.

> **Síntesis:** La exploración debería ajustarse según la mejora del aprendizaje y el conocimiento del espacio, no solo según el tiempo, y puede variar incluso dentro de un episodio. Recompensas y exploración son los dos grandes campos donde se puede ser creativo.

---

## Algoritmos de inversión con aprendizaje por refuerzo

### Inversión frente a ejecución

El término "trading algorítmico" genera confusión. Conviene distinguir dos vertientes:

- **Algoritmos de inversión:** responden a qué comprar o vender y cuándo; su objetivo es ganar dinero. Por ejemplo, deciden "compra hoy un millón de títulos de Santander".
- **Algoritmos de ejecución:** reciben esa orden y la materializan al mejor precio posible, minimizando costes.

Como ejemplo ilustrativo de inversión con RL se muestra un algoritmo muy sencillo cuyo estado incluye el ratio de Sharpe de los últimos 15, 30 y 60 días, con el objetivo de optimizarlo, útil para identificar los componentes del problema.

### La complejidad de los mercados

Se estima que hay unos $10^{80}$ átomos en el universo y unas $10^{123}$ partidas de ajedrez posibles; aun así, el RL ha producido agentes capaces de ganar a cualquier jugador humano, aunque el juego no esté formalmente resuelto. Los mercados financieros son mucho más complejos:

- El ajedrez es muy determinista: importa sobre todo la posición. En los mercados, la varianza depende de una infinidad de factores, y no se puede pretender capturarla toda.
- Los problemas no son estacionarios: un algoritmo puede funcionar en un régimen de mercado y no en otro, y al ponerlo en producción las dinámicas cambian. Sobreajustar al histórico garantiza fallar en el futuro.
- Las estrategias tienen capacidad de absorción limitada: algo que funciona con poco capital o en mercados poco líquidos deja de funcionar al escalar.
- Las estrategias se agotan: cuando se publican y otros las replican, dejan de funcionar.
- Hay riesgo de contar dos veces la misma información: añadir todas las noticias posibles puede ser redundante si ya están descontadas en el precio. La hipótesis de mercados eficientes, en sus distintas versiones, sostiene que el precio refleja la información pública disponible; quienes buscan ventaja aprovechan los sesgos con los que el mercado la pondera.
- El mercado puede permanecer irracional más tiempo del que uno puede permanecer solvente: aunque un activo esté sobrevalorado, ponerse corto cuesta dinero mientras sigue subiendo; y uno infravalorado puede seguir así durante años.

### Definición del objetivo

Lo primero, y lo que condiciona todos los componentes posteriores, es definir con gran precisión qué problema específico se quiere resolver. Dinero no es lo mismo que utilidad: los sistemas de RL maximizan la utilidad, la suma de recompensas descontadas, y qué es utilidad depende de cada inversor. Una formulación ilustrativa sería el retorno esperado ponderado por la aversión al riesgo, midiendo el riesgo como la volatilidad sufrida durante la inversión:

$$U = \mathbb{E}[R] - \lambda\,\sigma$$

Una vez fijado el objetivo, se define el planteamiento completo del problema. Por ejemplo, para "ganar dinero" según esa fórmula:

1. Un algoritmo analiza activos individuales y, en lugar de predecir el precio o el rendimiento absoluto, emite una señal binaria de sentimiento positivo o negativo.
2. Con esas señales se construye un *ranking* de activos.
3. Otro algoritmo, a partir del sentimiento y de las correlaciones entre activos, optimiza una cartera diversificada.

Podría haberse planteado de otro modo, por ejemplo prediciendo el precio de mañana: si se consiguiera, ganar dinero sería trivial, pero el problema es mucho más difícil que comparar si un activo lo hará mejor que otro. Este último enfoque busca el alfa relativo: ambos activos pueden caer, pero el mejor caerá menos.

Algunos tipos de objetivos habituales, que pueden combinarse y ponderarse entre sí, son:

- Retornos absolutos.
- Retornos relativos a un índice o *benchmark*.
- Hacerlo mejor en la selección relativa entre activos.
- Maximizar el ratio de Sharpe (por ejemplo, para después apalancar la estrategia).
- Retornos estables en el tiempo (*information ratio*).
- Minimizar el *tracking error* respecto a un índice (como seguir el IBEX 35).
- Minimizar la caída máxima (*drawdown*): un inversor cercano a la jubilación que no acepta perder más de un 20 %.

A estos objetivos se añaden restricciones: no operar nunca en corto, mantener ciertos sistemas de control, etc.

Cuanto más específicos y relativos sean los objetivos, más fácil será obtener buenos resultados, aunque nunca será fácil. Predecir si la bolsa sube mañana depende de infinitos factores; limitarse a Santander los reduce; comparar el retorno relativo entre Santander y BBVA los reduce aún más. De forma ilustrativa, el movimiento semanal de un valor como Repsol puede depender en torno a un 70 % de la economía, otra parte importante del sector, y solo una minoría (del orden de un 5 %) del riesgo idiosincrático. Si se comparan solo petroleras y se asume que el petróleo les afecta por igual, ese factor se puede ignorar; pero si una compañía cubre siempre su exposición al petróleo y otra no, la diferencia entre ambas depende precisamente de la volatilidad del crudo. Reducir la varianza a explicar permite pensar mejor qué características y recompensas utilizar.

### Episodios y steps

Al no disponer de un entorno importado, hay que construirlo. Un episodio natural es un horizonte temporal coherente con el objetivo (por ejemplo, un trimestre si se buscan buenos resultados trimestrales). Los *steps* se corresponden con la frecuencia con la que se quiere reevaluar o rebalancear la posición: un fondo que solo puede reorganizar su cartera una vez a la semana tendrá steps semanales.

Los criterios pueden ser puramente temporales (diarios, trimestrales…) o basados en eventos: un determinado volumen negociado, ciertos movimientos del mercado, etc. No siempre hace falta resolución de milisegundos: eso es relevante para estrategias de alta frecuencia que explotan ineficiencias temporales del libro y necesitan estar físicamente cerca de los sistemas de órdenes; para una estrategia basada en medias móviles de 20 y 60 sesiones es innecesario. De hecho, incluso los libros de órdenes "en tiempo real" que se muestran a un *trader* tienen una frecuencia de refresco y se saltan pasos intermedios.

### Factor de descuento

El factor de descuento γ debe calibrarse según la longitud del episodio y el número de steps. Un γ bajo da más peso a lo inmediato; si se quiere que el agente busque las mejores oportunidades a lo largo de toda la sesión y no le importa cuándo consigue el retorno siempre que lo logre al final, γ debe ser alto. Si se calibra mal (por ejemplo, si la recompensa obtenida al final del trimestre vale mucho menos que al principio), el agente tenderá a operar casi siempre al principio.

La forma de calibrarlo es razonar hacia atrás: cuántos steps tiene el episodio y cuánto peso deben conservar las recompensas lejanas. Valores que parecen altos no lo son: $0{,}95^{50} \approx 0{,}077$, es decir, tras 50 pasos la recompensa apenas pesa un 7–8 %. Para episodios largos pueden necesitarse valores del orden de 0,999. El coste del dinero puede ser otra referencia para fijarlo.

### Características

Las características dependen del objetivo y de los steps: un algoritmo trimestral no necesita datos minutales y uno intradiario sí. Todo está interconectado. Se buscan los elementos que pueden generar alfa:

- **Factores:** variables que a largo plazo se han correlacionado con mejores retornos, como *momentum*, baja volatilidad (*low volatility*) o *value* (basado en ratios financieros).
- **Análisis fundamental y técnico:** activos infra o sobrevalorados (*mispriced*), sobrecomprados o sobrevendidos (*overbought/oversold*).
- **Riesgo específico de cada activo:** qué determina que ese activo tenga un buen o mal año. Para Santander, los tipos de interés y sus expectativas; para una petrolera que cubre sus posiciones de crudo, la evolución del petróleo frente a sus competidores (si el crudo sube y está cubierta, lo hará mejor; si baja y sigue pagando caro, peor).

El modelo no es una varita mágica: no basta con pasarle información en bruto. Cuanto más "masticada" esté la información con conocimiento de negocio, mejor; casi es condición necesaria. En un modelo de *scoring* para préstamos al consumo se pueden pasar todas las transacciones de un cliente (entre 300 y 700 al año para una persona media en España) y dejar que un sistema extraiga *embeddings* y relaciones, o bien categorizarlas y construir variables informativas como la tasa de ahorro, el gasto en casinos o la existencia de recobros, que es muy predictiva del impago. Ambas aproximaciones son válidas; la de datos en bruto se explora para evitar los sesgos del analista de riesgos tradicional y descubrir relaciones más complejas.

Cuando el universo es amplio (por ejemplo, rankings mensuales sobre miles de empresas), una variable macro como el precio del petróleo será ruido para muchas compañías. Conviene añadir capas previas: aislar sectores (petroleras, tecnológicas…), hacer *rankings de rankings* y construir subsistemas que interactúan, de forma análoga a los sistemas con varios agentes especializados (análisis fundamental, macro, etc.). En la evaluación de trabajos, el planteamiento del problema y la lógica de cada paso pesan más que los resultados, dadas las limitaciones de tiempo y recursos.

### Recompensas

Si el objetivo está bien definido y responde a una fórmula concreta, la recompensa puede derivarse de él y darse al final del episodio. También pueden darse recompensas intermedias (*reward shaping*), evaluando la situación en cada momento, tanto si se toma una acción activa como si se mantiene, e incluso cuando no se está invertido, ya que no estarlo tiene un coste de oportunidad. Las recompensas intermedias ayudan con los problemas de *feedback* escaso, pero introducen sesgos: si se premia al agente por mejorar su alfa respecto al índice en cuanto aparecen buenas oportunidades, puede invertir todo su capital pronto y perder oportunidades mucho mejores que surgen al final. Puede compensarse con una ponderación entre recompensas intermedias y finales.

### Acciones

Cuanto más simples y menos acciones, mejor; la base es el "triciclo": comprar, vender, mantener. La cuestión clave son los grados de libertad que se quieren dar al agente. Puede ser binario (comprado o vendido, con un tamaño fijo, como un 5 % de la cartera) o continuo (qué porcentaje invertir entre 0 y 10 %). Un espacio aparentemente continuo puede discretizarse: se ofrecen las opciones "aumentar un 1 %", "reducir un 1 %" o "mantener", y se pregunta al agente repetidamente hasta que decide mantener.

Esto exige incluir en el estado información interna, como la posición actual en cartera, porque las decisiones afectan a los estados: querer aumentar un 1 % depende de si ya se tiene un 4 % o un 6 %. Por eso no es trivial construir etiquetas para un supervisado. Pueden añadirse características como el riesgo por concentración que supondría aumentar o reducir la posición, combinadas con el sentimiento calculado por otro subsistema; bien normalizadas, permiten al algoritmo decidir si aumentar la exposición.

También pueden imponerse condiciones: comprar un 5 % solo si hay volumen suficiente en el mercado (si no, un 2 %), límites de apalancamiento (nunca más de un 5–10 %), no operar en corto o evitar una rotación excesiva.

### Validación, costes e impacto de mercado

Con datos diarios y poco impacto, el *backtesting* es mucho más sencillo; en ese caso cabe preguntarse incluso si basta con un supervisado más un sistema de reglas que gestione la cartera. Si se opera intradía o con importes materiales, hay que modelar si las órdenes se ejecutan o no, la liquidez del activo y el impacto en el mercado.

Los primeros algoritmos de RL en finanzas aparecieron en los mercados monetarios, donde la enorme liquidez permite asumir que el agente no impacta en el mercado (solo en sus estados internos), lo que hace el entrenamiento sobre histórico más realista. Una alternativa simplificada es penalizar cada operación con un coste fijo estimado (por ejemplo, 20 puntos básicos de impacto para cierto volumen). Lo habitual es empezar asumiendo cero costes y luego estresar el modelo añadiendo costes de *trading* e impacto. Si se dispone de órdenes reales, se calibran los modelos comparando lo ocurrido con lo que predice el simulador.

### Alineación entre recompensas y objetivo

Las recompensas deben estar alineadas con el objetivo. Si el objetivo son retornos absolutos (por ejemplo, un 2–3 % anual pero siempre positivo, como un depósito), perder dinero es hacerlo mal; existen estrategias *market neutral* que combinan posiciones largas y cortas para aislar el mercado y explotar solo la diferencia entre activos. Si el objetivo es el alfa relativo, perder dinero pero menos que el *benchmark* es hacerlo bien, y la recompensa debe reconocerlo.

Al presentar resultados conviene separar la parte de IA (si ha aprendido, técnicas de validación) de la financiera (si funciona). Un modelo que pierde dinero puede estar superando al *benchmark*, y uno que gana mucho puede limitarse a replicarlo. Una comparación fija en el tiempo no suele ser suficiente.

> **Síntesis:** Los mercados son más complejos que el ajedrez: no estacionarios, con capacidad limitada y estrategias que se agotan. Todo parte de un objetivo muy concreto (utilidad, no dinero), del que se derivan episodios, γ, características, recompensas y acciones. Los objetivos específicos y relativos reducen la varianza a explicar, la información debe llegar "masticada" al modelo y las recompensas deben estar alineadas con el objetivo.

---

## Algoritmos de ejecución: fundamentos y benchmarks clásicos

### Órdenes madre e hijas

Una orden pequeña (1.000 €) se ejecuta de una vez. Una orden de diez millones no puede introducirse de golpe en el mercado: se divide en el tiempo en órdenes hijas a partir de la orden madre, dentro de un horizonte finito. Uno de los objetivos posibles es el precio medio ponderado por volumen obtenido:

$$\text{VWAP} = \frac{\sum_i q_i\,p_i}{\sum_i q_i}$$

donde $q_i$ es el volumen de cada hija y $p_i$ su precio. El VWAP (*Volume Weighted Average Price*) es a la vez una métrica y un algoritmo.

### Impacto de mercado frente a riesgo de ejecución

Igual que en inversión existe el compromiso entre retorno y riesgo, en ejecución existe el compromiso entre **impacto de mercado** y **riesgo de ejecución**, ponderados por la aversión al riesgo de no ejecutar:

- **Impacto de mercado:** ejecutar mucho volumen de golpe barre posiciones del libro y empeora el precio. Repartir en el tiempo lo reduce.
- **Riesgo de ejecución:** si se espera demasiado, el precio puede moverse en contra (se quería comprar a 7,50 € y el precio sube), y la estrategia que justificaba la orden deja de ejecutarse como se pretendía.

El equilibrio depende de la urgencia, que se resume en:

- **Alpha decay:** la erosión del potencial retorno de la estrategia si pasa el tiempo. En el extremo, una estrategia de alta frecuencia que explota una ineficiencia efímera tiene urgencia máxima; un inversor fundamental a 20 años puede ejecutar durante toda la semana.
- **Precios de referencia:** si se quiere un precio concreto (por ejemplo, fondos que se miden contra el cierre), la urgencia aumenta cerca de ese momento.

Sin urgencia, a largo plazo el riesgo de ejecución tiende a neutralizarse (unas veces esperar sale bien y otras mal), mientras que el impacto de mercado se paga sistemáticamente si se ejecuta deprisa.

### Tipos de algoritmos de ejecución

- **De calendario (*schedule*):** baja urgencia y bajo impacto; disponen de un tiempo y siguen un patrón predefinido para repartir la orden.
- **Oportunistas:** aprovechan momentos de liquidez concreta en el mercado.
- **De urgencia (precio de llegada):** buscan un precio lo más próximo posible al de llegada de la orden, ejecutando lo máximo posible al principio.
- **De enrutamiento:** comparan distintos centros de negociación (*venues*) e incluso buscan liquidez oculta en *dark pools*.

Los de calendario son los más sencillos y en los que se centra la sesión.

### Objetivo del caso de estudio

Se quiere un algoritmo de ejecución de tipo calendario:

- Ejecutar una orden de compra con el menor impacto de mercado posible y baja urgencia (sin consideración por el precio de llegada).
- Ejecutar la orden en su totalidad (los diez millones de títulos, no ocho).
- Medir el éxito mediante el *VWAP slippage*: la comparación del precio medio propio con el VWAP del mercado en el mismo periodo. Si el precio medio propio es inferior al del mercado, la ejecución ha tenido éxito.
- Opcionalmente, controlar la dispersión de resultados: un algoritmo puede lograr una media excelente siendo muy agresivo, con algunos resultados muy buenos y otros muy malos. Puede exigirse además una dispersión reducida, para que el usuario sepa qué esperar.

### Benchmarks: TWAP, VWAP y POV

Los algoritmos clásicos sirven como *benchmark* (programados y probados sobre históricos y simuladores) y como guía para la exploración: si los resultados se acercan al benchmark, se puede ir reduciendo. Para cada uno hay que entender cómo funciona, cuáles son sus limitaciones y si alguna puede abordarse con IA, ya sea reemplazándolo por completo o mejorando solo algún componente. Si un algoritmo fuese perfecto, no habría dónde añadir valor.

**TWAP (*Time Weighted Average Price*).** El usuario indica el inicio, el fin y el número de títulos; el algoritmo reparte órdenes hijas de tamaño fijo uniformemente en el tiempo. Por ejemplo, 1.000 títulos en 100 minutos: 100 títulos cada 10 minutos. El volumen acumulado propio es una recta, mientras que el del mercado tiene momentos de más y menos actividad. Si el mercado concentra volumen justo cuando el precio está bajo, el precio medio propio queda por encima del de mercado y no siempre se recupera. Es insensible al comportamiento del mercado: unas veces sale bien y otras mal, con dispersión.

**VWAP.** Incorpora el conocimiento de que el volumen se concentra en la apertura y, sobre todo, en el cierre, quedando más desierto a mediodía. Calcula el perfil medio de volumen por franja horaria de las últimas semanas y ajusta el calendario a él. Mejora el impacto respecto al TWAP, pero la expectativa es un predictor imperfecto: hay días en que el mercado ejecuta proporcionalmente más o menos de lo esperado en cada franja.

**POV (*Percentage of Volume*).** En lugar de predecir la liquidez, sigue al mercado: ejecuta un porcentaje del volumen negociado. Un POV del 50 % (5 títulos por cada 10 del mercado) es extremadamente agresivo; en España lo habitual es un 10–20 %, raramente un 30 %. El volumen acumulado propio replica el del mercado, y tras ejecuciones fuertes se lanzan varias hijas para alcanzarlo, de modo que el precio apenas se desvía del de mercado. Sus limitaciones son la dependencia del mercado (con un POV del 10 %, ejecutar un millón de títulos requiere que el mercado negocie diez millones; si no, la orden queda incompleta) y el coste de llegar segundo, cuando otros ya han consumido la liquidez.

En resumen: el TWAP es insensible al mercado, el VWAP se apoya en un predictor imperfecto y el POV sigue completamente al mercado con riesgo de ejecución y el coste de ser segundo. En términos de coste medio y dispersión, el POV tiene un coste algo mayor pero resultados muy estables, mientras que TWAP y VWAP pagan menos en media con mayor dispersión.

Pese a ello, el POV es el más utilizado. Un intermediario que recibe órdenes de clientes no puede ofrecer resultados muy inestables (unas veces −20 pb y otras +20 pb, además con clientes distintos cada vez): prefiere un coste previsible de unos 7 pb frente a una media de 3 pb que a veces se dispara a 20. En la experiencia de BME, aproximadamente un 5 % de las órdenes se ejecutaba con TWAP, un 15 % con VWAP y un 80 % con POV, a través de una plataforma ofrecida a otras entidades, cuyos clientes elegían el algoritmo y sus parámetros.

> **Síntesis:** La ejecución divide una orden madre en hijas para equilibrar impacto de mercado y riesgo de ejecución según la urgencia. Los benchmarks clásicos son TWAP (uniforme en el tiempo), VWAP (perfil medio de volumen) y POV (porcentaje del volumen real); el POV domina en la práctica por la estabilidad de sus resultados.

---

## Diseño de un TWAP mejorado con aprendizaje por refuerzo

### Mejoras basadas en reglas y sus límites

El TWAP clásico decide de forma arbitraria tres cosas: momentos temporales fijos, tamaño fijo de las hijas y tipo de orden (agresiva al mercado, pasiva limitada, pegada…). Hay muchas mejoras razonables:

- Ajustar el tamaño de las hijas a la liquidez: con mucha liquidez y *spread* estrecho, ejecutar más; con *spread* amplio, ejecutar menos y dejar parte para el siguiente punto.
- Tras una ejecución que acaba de consumir liquidez y ampliar el *spread* (por ejemplo, de 10 a 12 pb), esperar unos segundos a que el libro se recupere antes de lanzar la orden agresiva.
- Colocar durante cada intervalo una orden pasiva o limitada; si se ejecuta, se cumple el calendario sin pagar el *spread*.
- Adelantar la ejecución dentro del intervalo si hay actividad en el mercado, añadiendo un toque de POV al calendario.

El TWAP real de BME ya incorporaba algunas de estas ideas: un perfil de liquidez por empresa (tamaño de hija en torno a la mitad de lo disponible en la primera posición del libro), un tiempo mínimo de recuperación del libro (mayor cuanto menos líquido es el activo) y aleatorización del tamaño de las hijas y de los intervalos (cada 8, 11 o 12 minutos en lugar de cada 10) para no revelar al mercado que hay un algoritmo ejecutando un plan.

El problema es que, al combinar varias reglas, el espacio de escenarios explota (la dimensionalidad crece y los condicionales se vuelven inmanejables) y hay que dar con la regla exacta para cada circunstancia. Además, las reglas tienen ruido: lo que a un experto le parece sensato (esperar a que se recupere la liquidez), otro lo rebate (si el libro se abre es porque la gente está ejecutando y conviene comprar ya). Esa dimensionalidad y ese ruido en la toma de decisiones son precisamente el argumento para usar aprendizaje por refuerzo: en lugar de programar las reglas a mano, se le da al agente la información relevante (frecuencia de *trades*, *spread* relativo a sus percentiles recientes…) y se deja que aprenda, a partir del histórico, qué decisión habría sido óptima. Con Q-learning, por ejemplo, el agente aprende literalmente esa tabla de reglas.

El RL puede apoyarse en otros subsistemas: agrupar activos por liquidez para entrenar algoritmos distintos, o un modelo supervisado que calcule la probabilidad de que una orden pasiva se ejecute en los próximos segundos, entrenado con las órdenes pasivas históricas y características como la frecuencia de *trades*, la volatilidad o el *spread*. Un agente con acciones agresiva/pasiva probablemente calcula internamente algo parecido; construir esa característica por fuera le da la información "masticada" y simplifica el aprendizaje. De hecho, solo con esa probabilidad y unas reglas ajustadas a mano ya podría mejorarse el TWAP sin RL.

### Objetivo y entorno

El objetivo es un "TWAP con esteroides": ejecutar órdenes de compra con bajo impacto, mejorando el *VWAP slippage* y, opcionalmente, la dispersión. El entorno genera episodios, envía al agente su estado actual, recibe la acción, la evalúa y devuelve la recompensa asociada y el nuevo estado, indicando si el episodio ha terminado.

### Episodios

Para un TWAP mejorado, el episodio se define a partir de lo que piden los clientes: horizonte temporal y tamaño de la orden. Se estudian las peticiones históricas de TWAP y se generan episodios a partir de esas distribuciones, normalizando el tamaño como porcentaje del volumen diario (un millón de títulos puede ser una orden grande o pequeña según el activo).

En una producción controlada se pueden limitar los episodios a órdenes sin excesivo volumen, porque en la cola de órdenes grandes habría que modelar seriamente las funciones de impacto. En la práctica se adelanta esta simplificación: órdenes del orden de 400 títulos, hijas de un título y sin costes de transacción (supuesto razonable con tarifas planas o promociones), de modo que basta con el histórico de precios para tener un simulador bastante realista. Es el "triciclo": si no funciona en este escenario tan controlado, no funcionará con órdenes de millones de títulos. También hay que dar variabilidad a los episodios (empresas, tamaños, horarios), aunque al principio puede convenir un único día y un único activo para verificar el aprendizaje.

### Acotar el problema

Este es posiblemente el punto más importante de la sesión: estructurar el problema y aislar sus partes. El TWAP tiene tres dimensiones de decisión (momento temporal, tamaño de la orden y tipo de orden), demasiadas para un solo algoritmo. Puede cubrirse una sola, o asignar algoritmos distintos a cada dimensión. Alternativas:

- **Momento temporal:** se mantiene el TWAP clásico (una ejecución cada 10 minutos, mismo tamaño y tipo), y el agente solo decide en qué instante dentro de cada intervalo ejecutar. Los resultados se parecerán mucho al TWAP porque se le da poca libertad, pero el problema queda muy acotado.
- **Tipo de orden:** momentos y tamaños los fija el TWAP; el agente elige el tipo de orden.
- **Tamaño:** mismos momentos y tipo; el agente elige entre la mitad, el mismo tamaño o un 50 % más.

La práctica adopta la primera vía de forma algo más amplia: el agente decide el momento temporal a lo largo de todo el episodio, con órdenes siempre agresivas y de un título. Aislar problemas y darles tratamientos específicos, con subsistemas que se complementan, es lo que hace que tengan solución y mejoren de verdad.

### Steps y resolución temporal

Los steps condicionan las características. Pueden ser temporales (cada 5 segundos, cada minuto) o basados en eventos (cada cambio relevante del libro, o al vencer una orden pasiva pendiente). Para ejecutar un millón de títulos, decidir cada minuto es una resolución muy buena: ningún *broker* pulsa el botón cada 5 segundos.

La resolución de decisión no tiene que coincidir con la resolución interna del simulador. Si solo se comparan "fotos" del libro en los momentos de decisión, se pierde lo ocurrido entre ellas: una orden limitada de compra a 7,07 parecería no ejecutada al pasar de 7,12 a 7,10, cuando en realidad el precio pudo tocar 7,03 con volumen suficiente para cubrirla. El simulador debe registrar lo que ocurre entre momentos de decisión para determinar correctamente si una orden se habría ejecutado.

### Probabilidades de ejecución como característica

Una orden limitada por debajo del precio actual se coloca pensando que alguien estará dispuesto a agredirla, por ejemplo porque hay mucha actividad en ambos lados. La probabilidad de ejecución depende de lo agresiva que sea la orden: un modelo supervisado puede estimar, para cada nivel de precio, la probabilidad de ejecución en los próximos segundos (quizá un 90 % a 7,10 y prácticamente un 0 % a 7,03, porque el mercado no suele moverse 10 céntimos en 5 segundos). Con esas probabilidades el algoritmo puede elegir, por ejemplo, 7,08: buen precio con probabilidad aún alta. Optimizar dónde colocar la orden pasiva que muchos TWAP ya usan durante cada intervalo es, por sí solo, un proyecto completo y muy acotado: una capa de *machine learning* en un punto concreto del proceso.

### Vector de características

Para diseñarlo hay que sentarse con el *broker* y preguntarle qué mira cuando ejecuta. Después se estructura el problema en dimensiones que expliquen la varianza:

- Características de la orden que se ejecuta.
- Características del activo.
- Condiciones del mercado en ese momento.

Otra forma de estructurarlo es separar variables internas o privadas (tamaño de la orden, volumen restante, tiempo restante) de variables externas (liquidez en la primera posición, frecuencia de operaciones, si las ejecuciones se concentran en un lado del libro, rendimientos a corto plazo).

Cada característica debe normalizarse según por qué es relevante, de forma que el agente la entienda igual para cualquier activo u orden:

- **Tamaño de la orden:** relevante porque una orden grande respecto al mercado exige más agresividad (menos órdenes pasivas). Se expresa como porcentaje del volumen del mercado.
- **Volumen restante:** quedan 500.000 títulos no dice nada; importa qué fracción queda de la orden inicial (un millón de títulos no significa lo mismo en Santander que en un valor poco líquido).
- **Tiempo restante:** también en porcentaje. Más útil aún es la relación entre ambos: si queda un 30 % del tiempo y un 50 % del volumen, hay que acelerar. La diferencia o el ratio entre tiempo y volumen restantes es la característica clave.
- **Liquidez:** relevante para saber si habría volumen suficiente para una orden agresiva; se expresa, por ejemplo, como si la primera posición supera o no el tamaño de la hija.

Un vector resultante podría ser: *spread* actual de 2 pb, probabilidad de ejecución del 85 %, tiempo restante del 25 % y el volumen restante correspondiente.

### Acciones

Dependen de qué dimensión se haya elegido. Si es el tipo de orden, las opciones son muchas: limitada (a qué precio), agresiva, pegada (en qué posición; si el libro se mueve, la orden se mueve con él), mantener o cancelar. Hay que plantearlas en función del objetivo y simplificarlas, porque más acciones introducen inestabilidad y ruido y superan la precisión que el algoritmo puede alcanzar. Los estudios ayudan: al analizar ejecuciones agresivas, en torno al 90 % solo barren la primera posición, un 5 % adicional llega a la segunda y muy pocas más allá.

Las acciones pueden ser dinámicas. Con tres acciones (limitada en primera posición, agresiva, mantener), "mantener" puede traducirse al principio de la ejecución en una orden pegada en la cuarta o quinta posición: en la práctica equivale a no hacer nada, pero existe una pequeña probabilidad de que alguien barra hasta ahí y se obtenga un buen precio. Al final de la ejecución, cuando hace falta más control, "mantener" significa no hacer nada. El agente solo activa "mantener" y el sistema aplica la lógica correspondiente.

Estas acciones pueden coexistir con reglas deterministas. El TWAP de BME mantenía órdenes muy profundas (hacia la novena posición) por si alguien barría el libro, algo que con miles de ejecuciones ocurre con cierta frecuencia. Del mismo modo, el tamaño de las hijas puede fijarse con estudios: si en Santander la primera posición suele tener unos 2.000 títulos y el mercado ejecuta típicamente en torno a 600, hijas de 1.000 títulos permiten aprovechar la liquidez y pasar desapercibido, quitándole esa decisión al algoritmo.

### Recompensas

Opciones posibles:

- **VWAP global:** al terminar la ejecución se compara el precio medio propio con el VWAP del mercado.
- **VWAP local:** se evalúa si en cada tramo se está haciendo mejor que el mercado.
- **Frente al benchmark alternativo:** en un TWAP mejorado, comparar cada acción con la que habría tomado el TWAP clásico.
- **Términos adicionales:** penalizar dejar volumen sin ejecutar (o premiar ejecutarlo todo) y penalizar desviarse demasiado de un plan TWAP típico.

Esto último tiene dos ventajas. Los clientes están acostumbrados al TWAP y se sentirían inseguros con un algoritmo que puede hacer cualquier cosa con su dinero; uno muy similar pero algo mejor es más aceptable. Además, facilita la calibración: con órdenes TWAP reales se puede comprobar si el simulador reproduce un impacto realista y, si el nuevo algoritmo se comporta de forma parecida, asumir que el simulador también es realista para él.

La calibración de los pesos es delicada: si se da mucho peso a ejecutar la totalidad, el agente intentará ejecutarlo todo al principio; si se da mucho peso al retorno, puede quedarse esperando un buen precio y dejar volumen pendiente. Hay que vigilar cada dimensión y los gráficos de comportamiento e ir ajustando.

**Por qué el VWAP global no es una recompensa factible.** Si el precio cae y el mercado ejecuta mucho, el agente que compra durante la caída se sitúa por debajo del VWAP del mercado. Pero si después el precio cae aún más y el mercado ejecuta todavía más volumen, el VWAP del mercado baja mucho y el agente, que ya ha consumido su volumen, termina por encima. Optimizar el VWAP global exige predecir no solo el precio futuro sino también dónde se concentrará el volumen, algo mucho más difícil que predecir un precio. La recompensa está perfectamente alineada con el objetivo, pero el agente no puede extraer relaciones entre sus características y esa recompensa, así que no aprende.

Las recompensas, igual que los objetivos, deben ser factibles: alineadas con el objetivo y predecibles a partir de las características. Un VWAP local hará mejor en media (aunque haya escenarios como el descrito). Más local aún es comparar con el TWAP en cada momento de decisión: si el TWAP habría comprado agresivamente a 7,10 y el agente coloca una limitada a 7,08, se observa qué ocurre. Si se ejecuta, la recompensa es de +2 céntimos; si no se ejecuta y se acaba el tiempo, el agente debe lanzar una agresiva a 7,13, con una recompensa de −3. Es una recompensa basada en el retorno, muy específica, local en el espacio temporal y relativa al benchmark, y se puede aprender con características como la probabilidad de ejecución. En inversión ocurre lo mismo: premiar con la rentabilidad absoluta a final de año equivale a tener el problema resuelto; lo factible es evaluar si localmente se ha hecho mejor o peor que el activo comparable.

### Agente y buffer de experiencias

El tamaño del *buffer* responde al compromiso entre independencia y obsolescencia: se quiere entrenar con experiencias independientes entre sí para no sesgar la red, pero no tantas que respondan a políticas antiguas. Más que en número de experiencias, conviene pensar en número de sesiones o episodios, según la diversidad que se necesite (regímenes alcistas, bajistas, planos). Con 100 sesiones podrían tenerse unas 30 de cada tipo; si resultan demasiado concentradas, 500 dan un repertorio más completo (días muy alcistas, algo alcistas, planos, bajistas). Como regla general unas 100, aunque en *CliffWalking* bastarían unas 10 porque hay pocas casuísticas. Si algunas situaciones relevantes aparecen con poca frecuencia, harán falta más partidas.

Para traducirlo a experiencias se multiplica el número de sesiones por los momentos de decisión de cada una (por ejemplo, 100 sesiones × 10 decisiones = 1.000 experiencias). También puede configurarse el *buffer* para almacenar episodios completos, registrando la duración de cada uno.

El *buffer* puede llenarse inicialmente con experiencias aleatorias, con ejecuciones históricas de algoritmos como el TWAP o con registros del propio *broker*. Aquí el compromiso es entre independencia y ruido: si las experiencias son ruido, mejor no llenarlo entero; si son útiles, puede llenarse más. Pero si se llena con experiencias de un TWAP clásico, la red puede ajustarse a ese comportamiento y no salir de él.

Con un espacio discretizado y sin aproximación funcional, el resultado sería una tabla de estados por acciones (por ejemplo, tres acciones) cuyos valores se actualizan con las repeticiones hasta converger; la política consiste en elegir en cada estado la acción de mayor valor.

### Resultados y restricciones de comportamiento

Además de las recompensas, hay que analizar métricas de comportamiento. En un trabajo de fin de máster se desarrollaron variantes conservadora, moderada y agresiva de un TWAP mejorado:

- **Conservador:** no puede desviarse mucho del plan tradicional, para dar seguridad al cliente. Puede imponerse por recompensas o por reglas deterministas: si se desvía demasiado, el sistema lo desautoriza y vuelve al plan original hasta que se acerque de nuevo. Su curva de volumen se parece mucho a la recta del TWAP con pequeñas desviaciones; en un escenario donde el mercado ejecuta mucho volumen al principio a precios bajos, no tiene libertad suficiente para cerrar la brecha.
- **Moderado:** se aleja más del plan, aprende a comprar más en ciertos momentos y empieza a cerrar la brecha; hay momentos en que no ejecuta nada, algo que un TWAP no se permite.
- **Agresivo:** aún más momentos sin ejecutar y otros en los que ejecuta mucho, con mejores precios.

El problema son los supuestos: con órdenes realistas, el comportamiento agresivo barre posiciones y el simulador calibrado con TWAP no garantiza su realismo. Solo con órdenes pequeñas (400 títulos, hijas de un título, sin costes) los resultados son creíbles. En ese contexto, el TWAP clásico obtenía un *slippage* negativo y el conservador lo mejoraba, superando al mercado (el gráfico de costes debe leerse invertido: en *slippage*, a la derecha es peor). Otra variante se comparaba con un POV para conseguir precios próximos ejecutando en los mismos momentos que el mercado.

Rascar 2–3 puntos en la compra y otros 2–3 en la venta equivale a ganar dinero: combinado con un algoritmo de venta, se asemeja a un algoritmo de alta frecuencia y podría interpretarse como de inversión. Pero su capacidad de absorción es mínima: al añadir costes de transacción las ganancias desaparecen (de unos +5 a unos −8 pb), aunque la diferencia relativa se mantenga.

### Referencias en la literatura

El primer artículo de RL aplicado a ejecución (2006) usaba Q-learning tabular, anterior al auge de las redes neuronales, con solo dos características: tiempo y volumen restantes. Con ellas ajustaba la agresividad de las acciones y mejoraba en torno a un 50 % frente a un benchmark que dejaba la orden en el libro y ejecutaba lo pendiente al final. Añadiendo características como el *spread* obtenía un 7–8 % adicional. El problema estaba muy acotado y el espacio de acciones era pequeño y discreto, condición necesaria para Q-learning; el artículo es breve (unas siete páginas). Más recientemente, JP Morgan desarrolló un algoritmo de ejecución basado en RL que, según se comenta, se retiró por ser una caja negra; tenía mucha flexibilidad (tamaño, momento y tipo de orden), lo que deja menos margen de control que acotar a una sola dimensión.

La lección de aquel trabajo fue que se intentó abarcar demasiado (momento temporal, tamaño y tipo de orden). Habría sido mejor centrarse únicamente en el tipo de orden (pegada o limitada) apoyado en la probabilidad de ejecución, estimada con datos históricos según el precio y la prioridad en la cola, con un árbol o cualquier modelo sencillo, sin necesidad de redes neuronales. Un problema así de acotado es muy valioso para un banco de inversión, que de hecho desarrolla internamente herramientas para que sus *brokers* vean estas probabilidades en sus terminales; el RL se añade para encontrar una regla mejor que la humana.

> **Síntesis:** Las reglas manuales para mejorar el TWAP chocan con la explosión de dimensionalidad y el ruido entre expertos, lo que justifica el RL. La clave es acotar el problema a una dimensión (momento, tamaño o tipo de orden), normalizar las características según su relevancia (especialmente la relación tiempo-volumen restantes), apoyarse en subsistemas supervisados como la probabilidad de ejecución y diseñar recompensas factibles: locales y relativas al benchmark, no el VWAP global.

---

## Cuándo usar aprendizaje por refuerzo frente a otras técnicas

En banca el RL todavía se usa poco, y muchas veces un problema bien planteado se resuelve con supervisado o incluso con métodos más simples. En el ejemplo de la orden pasiva, si un modelo supervisado da la probabilidad de ejecución de cada nivel de precio (80 %, 60 %, 50 %, 10 %) y se sabe que la alternativa agresiva cuesta de media unos 3 pb sobre el precio medio del libro, se puede calcular de forma determinista la utilidad esperada de cada acción:

$$\mathbb{E}[U] = p_{\text{ejec}}\cdot \text{ahorro} - (1-p_{\text{ejec}})\cdot \text{coste agresiva}$$

Por ejemplo, con un ahorro de 2 pb y una probabilidad del 80 %: $0{,}8\cdot 2 - 0{,}2\cdot 3 = 1{,}0$ pb. Esto es programación dinámica: probabilidades de transición entre escenarios y recompensas de cada uno, sin necesidad de un agente. Puede explicar el grueso de la varianza; el RL aporta valor añadiendo información (frecuencia de *trades*, *spread*) que modifica esa esperanza, y la solución matemática clásica se convierte en su *benchmark*. Hay mucho valor por capturar aplicando correctamente el *machine learning* clásico antes de recurrir a redes neuronales.

Los argumentos a favor del RL son el ruido en la toma de decisiones o en las etiquetas, la interacción con un entorno que cambia por las propias acciones y la existencia de patrones históricos que se sabe que no son óptimos y se quieren superar con una métrica clara. El RL puede resolver la mayoría de problemas supervisados y es más potente porque tiene en cuenta las interacciones, pero arrastra sus escollos: recompensas, exploración y entorno. Con un simulador de mercado que recoja bien los impactos, se pueden generar escenarios que nadie más ha visto, y como son infinitos las etiquetas no sirven. En la conocida metáfora del pastel atribuida a Yann LeCun, el bizcocho es el aprendizaje sin etiquetas, el glaseado el supervisado y la guinda el aprendizaje por refuerzo.

Demis Hassabis (DeepMind) defendía que el futuro de la IA estaba en el RL, porque los problemas reales son infinitos y no responden a etiquetas finitas; su limitación siempre fue construir simuladores fuera de los juegos (simular una carretera o una rotonda para un coche autónomo). Con la llegada de los modelos generativos, la visión es que la combinación de IA generativa y RL marcará el camino (ya se usa RL con *feedback* humano en los LLM). Los modelos generativos entienden contextos y empiezan a generar entornos y situaciones: se han puesto LLM a jugar a Pokémon interpretando la pantalla y tomando decisiones sin RL, aunque todavía se pierden; combinarlos con *feedback* sobre cómo lo están haciendo podría mejorar las siguientes versiones. Los juegos de Atari, con acciones muy limitadas y simuladores controlados, siguen siendo el banco de pruebas de los artículos. En un simulador sencillo de aparcamiento, el agente necesita decenas de miles de repeticiones y aún falla de forma aparentemente aleatoria, y eso sin coches en movimiento ni obstáculos; la capacidad de los modelos generativos para entender que "hay un obstáculo y no se puede seguir recto" es lo que podría aportar generalización, aunque todavía no traducen bien ese entendimiento en acciones.

> **Síntesis:** Antes de recurrir al RL conviene comprobar si un supervisado o un cálculo de utilidad esperada (programación dinámica) ya explica la mayor parte del problema; esa solución sirve además de benchmark. El RL aporta valor con ruido en las decisiones, entornos cambiantes y simuladores, y su combinación con IA generativa es una línea prometedora.

---

## La práctica: algoritmo de ejecución con RL

### Evaluación

- **3,5 puntos:** completar el notebook de ejecución (con instrucciones y huecos) y comprobar que funciona hasta el final.
- **3,5 puntos:** modificar el sistema de recompensas para replicar el comportamiento de un TWAP.
- **1,5 puntos:** ajustar ε no en función del número de episodios, sino de otro criterio (por ejemplo, la mejora del aprendizaje).
- **1,5 puntos:** libertad absoluta para aplicar otro conocimiento del máster.

Ideas para el último apartado: modificar el TWAP para obtener menor (o mayor) dispersión; definir recompensas para que el agente consuma solo una parte del volumen, terminando aproximadamente en el rango del 80–95 % (sin apurar demasiado, pero llegando hasta el final), lo que obliga a calibrar un factor extremo como es terminar en un momento concreto; o desarrollar una idea vista en clase (exploración, *buffer* dinámico…) explicando el razonamiento y la implementación.

### Entorno y datos

No es necesario usar el contenedor; basta con PyTorch y NumPy, porque los datos están en ficheros *pickle* (hay versiones antiguas y nuevas, iguales salvo por compatibilidad con versiones de *pandas*). Tampoco hay requisitos sobre el algoritmo: está planteado para un Double DQN, pero vale cualquier otro, incluido un Q-learning tabular, siempre que se respete la parametría indicada.

Los datos incluyen Repsol y Santander (basta con uno) en conjuntos de entrenamiento, validación y test, que pueden juntarse: aproximadamente los primeros 60 días hábiles de 2018 para entrenamiento, los primeros 30 de 2019 para validación y los días 30 a 60 de 2019 para test. Son un diccionario por días con fotos cada 5 segundos de 13:00 a 17:25 que contienen:

- Precio y volumen de la mejor posición de compra y de venta.
- Último precio ejecutado.
- Volumen acumulado de la sesión hasta ese punto (por eso las series ya empiezan con volumen).
- Día de la sesión.

Se incluyen dos ficheros opcionales: un libro de órdenes con 3–4 niveles de profundidad y las ejecuciones del día con su precio y nivel de agresión (hasta qué posición barrieron).

### Supuestos y parámetros

- Los episodios no tienen que cubrir la sesión entera: pueden durar, por ejemplo, entre 90 minutos y 2 horas, como un TWAP normal.
- Las hijas son de un título, con cero impacto y cero costes de transacción.
- Con fotos cada 5 segundos hay 12 steps por minuto, es decir, 720 por hora. El episodio debe tener entre 400 y 600 steps (modificable).
- El volumen a ejecutar fija la flexibilidad del agente: con 720 steps y 720 títulos debe ejecutar en todos los steps (ninguna flexibilidad); con 360 ejecutaría uno de cada dos. Con un ratio de ejecución en torno al 10 %, se obtiene una orden del orden de 65 títulos, y el gráfico final mostrará unas 65 barras de ejecución.
- El *lookback* añade unos 60 steps previos al episodio (*episode full*) para calcular características móviles.

### Estructura del código

El fichero principal define una clase de entorno con varias partes por completar, y un laboratorio de ejecución con las funciones extraídas de la clase en el orden lógico, para trabajarlas paso a paso y luego copiarlas a la clase (añadiendo `self` donde haga falta).

- **Generación de parámetros del episodio:** número de steps y volumen a ejecutar.
- **`reset`:** genera una partida con esos parámetros (elige activo, día y hora de inicio), inicializa variables, precalcula información útil (por ejemplo, el VWAP del mercado en ese periodo, posible porque el agente no impacta en el mercado) y devuelve la primera observación: tiempo restante y volumen restante.
- **Bucle de entrenamiento:** el bucle típico por episodios (con el ε-decay clásico como punto de partida), registrando listas de métricas; el agente explora con probabilidad ε y explota en caso contrario.
- **`step`:** la función más importante. Recibe la acción, la evalúa para obtener la recompensa, avanza una posición, comprueba la condición de parada (volumen completado o fin del tiempo) y devuelve el nuevo estado, la recompensa, si ha terminado y un diccionario de información. Opcionalmente calcula el VWAP de mercado hasta ese momento para evaluar el rendimiento parcial, aunque no es necesario porque las recompensas no tienen que depender del rendimiento.
- **`reward`:** donde se calibran las recompensas del segundo ejercicio.

Las variables principales son: número de steps, volumen a ejecutar (50–60 títulos), diccionario de acciones (comprar o mantener, dos acciones), número de características (dos: tiempo y volumen), el *DataFrame* del episodio y del episodio completo, el VWAP de mercado, los títulos ejecutados por el mercado en cada intervalo, la posición actual, lo ejecutado y los históricos de recompensas y acciones.

### Replicar el TWAP

Un TWAP puede hacerse de forma determinista solo con tiempo y volumen restantes: si se va por delante del plan, no se ejecuta; si se va igual o por detrás, se lanza una hija. Así, ambos avanzan de la mano y el volumen acumulado sigue la diagonal. Al ser una regla de unos pocos `if` con escenarios finitos, incluso un Q-learning tabular basta: estados "volumen por encima del tiempo" o "igual o por debajo", acciones ejecutar o no ejecutar, una matriz de 2×2. El ejercicio pide llegar a ese comportamiento mediante recompensas; se puede reescribir el notebook por completo siempre que se use la parametría indicada.

### Precio de ejecución

Con fotos cada 5 segundos no se sabe exactamente a qué precio se ejecutan las operaciones entre fotos. El código calcula dos precios: uno sencillo y sesgado (el de la foto, asumiendo latencia cero) y otro más realista. Hay que construir esas aproximaciones: por ejemplo, el precio medio de los precios medios entre fotos consecutivas, asumiendo que las operaciones se reparten entre ambos lados, o una interpolación teniendo en cuenta una latencia supuesta (por ejemplo, 2 segundos). Este tipo de supuestos es justo lo que hay que hacer al programar algoritmos y modelar el impacto cuando no se dispone de información ejecución a ejecución, para sacar el máximo provecho de las fotos.

### Entrega

La exposición será el día 18, de unos 10–15 minutos por grupo y sin necesidad de diapositivas. Los grupos deben comunicar su nombre y su preferencia horaria por correo (preferiblemente al del trabajo); la lista de turnos se publicará en OneDrive.

> **Síntesis:** La práctica consiste en completar un entorno de ejecución sobre datos de Repsol o Santander (fotos de 5 s, hijas de un título, sin impacto ni costes), replicar un TWAP mediante recompensas usando tiempo y volumen restantes, adaptar ε a la mejora del aprendizaje y proponer una extensión libre. Las aproximaciones al precio de ejecución entre fotos son parte esencial del modelado.
