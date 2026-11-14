# Aprendizaje por refuerzo en la práctica: diseño de componentes — 6 de noviembre de 2026 (B6)

## Índice
1. [Enfoque de la sesión](#1-enfoque-de-la-sesión)
2. [Repaso: valores, Q-valores y política](#2-repaso-valores-q-valores-y-política)
3. [Prueba y error: la tabla Q como diccionario de experiencias](#3-prueba-y-error-la-tabla-q-como-diccionario-de-experiencias)
4. [Propiedad de Markov y diseño del estado](#4-propiedad-de-markov-y-diseño-del-estado)
5. [Cuándo usar aprendizaje por refuerzo frente a supervisado](#5-cuándo-usar-aprendizaje-por-refuerzo-frente-a-supervisado)
6. [Utilidad, descuento temporal y ecuación recursiva](#6-utilidad-descuento-temporal-y-ecuación-recursiva)
7. [Montecarlo, programación dinámica y diferencias temporales](#7-montecarlo-programación-dinámica-y-diferencias-temporales)
8. [Q-learning: regla de actualización y ejemplo numérico](#8-q-learning-regla-de-actualización-y-ejemplo-numérico)
9. [SARSA, Expected SARSA, Double Q-learning y la búsqueda de estabilidad](#9-sarsa-expected-sarsa-double-q-learning-y-la-búsqueda-de-estabilidad)
10. [Material de código y entorno de trabajo](#10-material-de-código-y-entorno-de-trabajo)
11. [De lo tabular a la aproximación funcional](#11-de-lo-tabular-a-la-aproximación-funcional)
12. [Deep Q-learning: replay buffer, red objetivo y variantes](#12-deep-q-learning-replay-buffer-red-objetivo-y-variantes)
13. [Un campo todavía abierto](#13-un-campo-todavía-abierto)
14. [Diseño de estados](#14-diseño-de-estados)
15. [Definición del step](#15-definición-del-step)
16. [Acciones: discretas frente a continuas](#16-acciones-discretas-frente-a-continuas)
17. [Objetivo y recompensas](#17-objetivo-y-recompensas)
18. [Política de exploración](#18-política-de-exploración)
19. [Tasa de aprendizaje α y no estacionariedad](#19-tasa-de-aprendizaje-α-y-no-estacionariedad)
20. [Calibración del factor de descuento γ](#20-calibración-del-factor-de-descuento-γ)
21. [Tamaño, inicialización y priorización del replay buffer](#21-tamaño-inicialización-y-priorización-del-replay-buffer)
22. [Construcción del entorno](#22-construcción-del-entorno)
23. [Cierre: justificar cada decisión](#23-cierre-justificar-cada-decisión)

---

## 1. Enfoque de la sesión

La sesión adopta un perfil mixto entre lo técnico y lo financiero: en lugar de profundizar en la derivación de cada algoritmo, se centra en **cómo definir en la práctica** cada componente de un sistema de aprendizaje por refuerzo (estados, steps, acciones, recompensas, γ, exploración, α, replay buffer y entorno) y en qué factores considerar al fijar valores concretos —por ejemplo, si γ debe ser 0,5 o 0,9—. La primera parte es un repaso de los fundamentos; la segunda, una discusión de criterios de diseño. En la sesión siguiente estos mismos componentes se aplican a casos financieros.

Conviene distinguir dos familias de algoritmos en mercados:

- **Algoritmos de inversión**: buscan un retorno (una utilidad que define el propio usuario).
- **Algoritmos de ejecución**: reciben órdenes de compra o venta ya decididas («quiero comprar Santander») e intentan ejecutarlas al mejor precio posible. Existen distintas formas de optimizarlos. El taller del bloque se centra principalmente en este segundo tipo.

El aprendizaje por refuerzo es hoy una de las áreas con mayor interés investigador. Buena parte del salto de calidad de los grandes modelos de lenguaje procede de una capa de aprendizaje por refuerzo que les indica qué respuestas son buenas y cuáles malas. Además, uno de los principales escollos históricos —construir el entorno en el que entrenar al agente— se ha vuelto más abordable gracias a la IA generativa. Es un campo relativamente inmaduro y con mucho potencial: ideas que funcionan muy bien en un problema pueden no funcionar en absoluto en otro parecido.

> **Síntesis:** La sesión se orienta al diseño práctico de los componentes de un sistema de RL. En finanzas se distinguen algoritmos de inversión (buscan retorno) y de ejecución (ejecutan órdenes al mejor precio); el taller se centrará en estos últimos.

---

## 2. Repaso: valores, Q-valores y política

Los elementos básicos son el **estado** (la situación del entorno), las **acciones** disponibles y la **recompensa**, tanto inmediata como futura. Sobre ellos se definen tres conceptos que conviene no confundir:

- **Q-valores** $Q(s,a)$: para cada estado, el valor asociado a cada una de las acciones disponibles.
- **Valores** $V(s)$: el valor de un estado (un día lluvioso, un día soleado), que **depende de la política** que se siga.
- **Política** $\pi$: la guía de actuación que indica qué hacer en cada estado. Puede ser determinista y fijada a mano («coge siempre el paraguas»), aleatoria, o aprendida por el algoritmo, que es el caso de interés.

Con el ejemplo del paraguas: si la política es «coge siempre el paraguas», el valor del estado lluvioso es alto (por ejemplo, 100), porque siempre se tomará la acción correcta. Si la política es aleatoria, el valor del mismo estado será cercano a 0, porque unas veces se cogerá el paraguas y otras no.

La **política óptima** coge el paraguas en un día lluvioso y no lo coge en uno soleado. En la práctica, se obtiene eligiendo en cada estado la acción que maximiza el Q-valor:

$$\pi^*(s) = \arg\max_a Q(s,a)$$

Aprender consiste en revivir experiencias una y otra vez para ir ajustando estas estimaciones. Hay dos grandes familias de métodos: los **basados en valor**, que ajustan directamente los valores, y los **basados en política**, que ajustan las probabilidades de elegir cada acción.

Un caso ilustrativo: si el entorno es un paseo aleatorio sin tendencia ni señal, el modelo aprende a no operar, porque ninguna estrategia alcista ni bajista aporta valor. La política resultante es simplemente tomar en cada estado la acción de mayor valor estimado, que en ese caso es no hacer nada.

> **Síntesis:** $Q(s,a)$ valora acciones, $V(s)$ valora estados bajo una política y la política es la guía de actuación. La política óptima toma en cada estado la acción que maximiza $Q$. Los métodos basados en valor ajustan valores; los basados en política ajustan probabilidades de acción.

---

## 3. Prueba y error: la tabla Q como diccionario de experiencias

El aprendizaje por refuerzo es, en esencia, **prueba y error y hacer medias**. Se prueba algo y se actualiza el conocimiento en función de la nueva experiencia, pero sin asignarle una confianza plena, porque la misma acción puede producir resultados distintos en ocasiones diferentes. Por eso se pondera en función de cuántas veces se ha repetido un mismo hecho.

Un agente recién «nacido» no conoce su espacio y empieza actuando de forma aleatoria para explorar las acciones. Si un día lluvioso decide no coger el paraguas, se moja: esa experiencia se traduce en una recompensa que el algoritmo puede entender, por ejemplo $-100$. Si un día soleado coge el paraguas, también es negativo, aunque menos ($-$algo menor), porque cargar con él es menos molesto que mojarse. Si un día lluvioso lo coge, la recompensa es positiva.

Lo que queda tras estas experiencias es un registro: **la tabla Q no es otra cosa que un diccionario de experiencias promediadas**. Ante un nuevo día lluvioso se consulta el diccionario y se elige la acción.

La necesidad de repetir muchas veces se debe a la **probabilidad de transición**: lo habitual no es saber con certeza si va a llover, sino observar, por ejemplo, un día nublado. Desde ese estado, a veces lloverá y a veces no; unas veces coger el paraguas saldrá bien y otras no. Tras vivir el día nublado miles o millones de veces, los valores convergen a un promedio, actualizado mediante un **factor de aprendizaje** $\alpha$.

Estos principios de prueba y error y ajuste gradual de creencias se aplican más allá del RL. Por ejemplo, en **modelos de elasticidad de precios** de productos bancarios —qué precio ofrecer a cada cliente según su perfil, su lealtad o su actividad con otras entidades— se prueban distintas ofertas y se van ajustando las creencias sobre qué grupos responden mejor. Un único experimento no se toma como verdad absoluta, porque su resultado puede deberse a circunstancias de ese mes; se vuelve a testear.

> **Síntesis:** La tabla Q es un diccionario de experiencias promediadas. Como las transiciones son estocásticas, cada experiencia se incorpora con un peso $\alpha$ y los valores convergen tras muchas repeticiones. El principio de ajustar creencias gradualmente sirve también fuera del RL (p. ej., elasticidades de precio).

---

## 4. Propiedad de Markov y diseño del estado

La **propiedad de Markov** establece que la probabilidad de pasar de un estado al siguiente depende únicamente del estado actual. Es la base de muchos problemas de RL y de otros sistemas.

Su consecuencia práctica es que el estado debe contener toda la información relevante para decidir. Si se entrena un coche para que no choque con el de delante, no basta con pasarle la distancia actual: con ella sola habría que pasarle también el estado anterior para que pudiera deducir implícitamente la velocidad. La información necesaria es la distancia **y** la velocidad.

Esto no significa que el estado no pueda contener información del pasado. **Incluir en el estado actual información del pasado no rompe la propiedad de Markov**; lo que la rompería es tener que remontarse a estados anteriores para decidir. Definir el estado como «el retorno de este activo en los últimos días es X %» es legítimo: la información ya está en el vector actual. En el juego *Breakout*, un solo fotograma no permite saber hacia dónde va la bola; dos fotogramas sí. Pasar información histórica en el estado no solo no rompe la propiedad, sino que muchas veces es necesario.

Un matiz práctico: si se usan precios como características, hay que **normalizarlos** para que sean comparables entre activos.

> **Síntesis:** El estado debe contener toda la información necesaria para decidir. Incluir información pasada dentro del vector de estado actual (retornos recientes, varios fotogramas) es compatible con Markov y a menudo imprescindible. Las características deben normalizarse.

---

## 5. Cuándo usar aprendizaje por refuerzo frente a supervisado

Una ventaja clave del RL es que, al no depender de etiquetas, el agente puede llegar a **comportarse mejor que el conocimiento con el que se habrían construido esas etiquetas**: en supervisado la máxima aspiración es imitar el patrón; en RL se puede intentar superarlo.

El RL tiene sentido cuando concurren:

- **Decisiones secuenciales**: muchas decisiones encadenadas (ajedrez, bolsa), con una infinidad de trayectorias posibles. No es una decisión aislada como coger o no el paraguas un día concreto, donde la respuesta pasada ya se conoce.
- **Interacción con el entorno**: las propias acciones llevan por caminos distintos.
- **Ruido en la toma de decisiones**: si se pregunta a un experto cuál es la mejor jugada, puede decir «mover el caballo» y otro «mover la reina». No hay una etiqueta clara.

**Regla práctica**: si el problema puede resolverse con aprendizaje supervisado, conviene hacerlo así, porque el RL exige construir un entorno y un sistema de recompensas, lo que es más costoso. Aun así, un sistema de RL bien diseñado puede abordar muchos problemas supervisados (el de la lluvia, por ejemplo).

### La información necesaria y los patrones

Un sistema de RL bien diseñado aprende un patrón si existe y si se le pasa la información que lo determina. Si el activo baja los lunes y sube el resto de la semana, y el estado no incluye el día de la semana, el patrón **no se aprenderá nunca**, ni con RL ni con supervisado, por muchas características que se añadan o por grande que sea la red. Antes de preguntarse por la arquitectura hay que preguntarse qué información se está pasando.

Pueden existir variables correlacionadas con la omitida (*confounders*): si no se pasa el día de la semana pero sí si ayer subió o bajó, y nunca hay dos bajadas seguidas, algo del patrón se captura igualmente.

Cuando los precios responden a dinámicas sin patrón (por ejemplo, una institución que vende masivamente por motivos ajenos a la información disponible), el agente no tiene nada que aprender.

### Impacto de las acciones

En supervisado, las etiquetas («este es buen momento de compra», «este de venta») se construyen sobre un histórico estático. Pero si se maneja capital relevante, **comprar en un punto altera el precio** que se habría visto y lo que ocurre después, invalidando esas etiquetas. Las consecuencias de las acciones deben modelizarse en el entorno; un entorno que las modelice perfectamente resolvería el problema.

El impacto no es solo sobre el mercado. El estado se define con **variables extrínsecas** (externas, públicas) y **variables privadas** (propias del agente, como la cartera). Si ya se tiene una posición concentrada en BBVA, comprar Santander puede no interesar aunque el mercado lo indique; tras la acción, el estado interno cambia. Es interacción con el entorno aunque no se mueva el precio. Con posiciones pequeñas el impacto de mercado es despreciable, pero la cartera propia puede seguir siendo relevante por riesgo de concentración.

> **Síntesis:** El RL es adecuado con decisiones secuenciales, interacción con el entorno y etiquetas ruidosas, y permite superar al patrón de referencia. Si el supervisado basta, es preferible. Ningún modelo aprende un patrón si falta la información que lo determina. Las acciones tienen consecuencias (sobre el mercado y sobre el estado privado) que el entorno debe modelizar.

---

## 6. Utilidad, descuento temporal y ecuación recursiva

El objetivo de un algoritmo de RL puede formularse de varias maneras equivalentes: maximizar la utilidad total o minimizar el coste de oportunidad comparando alternativas. Pensar en términos de coste de oportunidad a veces simplifica el problema y centra la atención en lo realmente importante.

Por definición, la **utilidad** es la suma de recompensas descontadas a lo largo del episodio:

$$U = r_0 + \gamma r_1 + \gamma^2 r_2 + \dots = \sum_{t=0}^{T} \gamma^t r_t$$

La recompensa inmediata no se descuenta; las siguientes se descuentan tanto más cuanto más alejadas estén en el tiempo. El descuento refleja el **valor temporal**: no es lo mismo tener el dinero hoy que dentro de un año.

La importancia de γ se ve con un **taxi autónomo**: si el trayecto paga 50 € y no hay descuento, al taxi le da igual ir por la calle más directa o dar la vuelta al mundo, porque recibirá los mismos 50 €. γ introduce el sentido de urgencia.

Si no hay urgencia, o el episodio tiene un número fijo de pasos conocido (diez pasos y termina), **γ = 1** (no se descuenta nada) es razonable y evita complicar el aprendizaje. En el tres en raya interesa ganar, no ganar en la segunda ronda. En muchos problemas lo que importa es cómo acaba el episodio (ganar la partida, ganar dinero a final de año), y un γ demasiado agresivo puede introducir ruido y comportamientos extraños.

La fórmula larga se simplifica en forma recursiva:

$$U_t = r_t + \gamma\, U_{t+1}$$

La utilidad es la recompensa inmediata más el valor futuro descontado. La recompensa inmediata la da el entorno; el valor futuro es una creencia, muy imprecisa al principio, que se va volviendo más precisa a medida que se juega. Esta descomposición es la base de los métodos de actualización.

> **Síntesis:** La utilidad es la suma de recompensas descontadas por γ, que introduce urgencia y valor temporal. Sin urgencia o con episodios de longitud fija, γ = 1 es razonable. La forma recursiva $U_t = r_t + \gamma U_{t+1}$ permite aprender a partir de creencias sobre el futuro que se refinan con la experiencia.

---

## 7. Montecarlo, programación dinámica y diferencias temporales

Existen tres grandes enfoques para estimar valores:

- **Montecarlo**: se completa un episodio entero y se promedian los resultados.
- **Programación dinámica**: desde el estado actual se consideran todas las opciones y sus consecuencias y se promedia. Funciona muy bien y converge mucho más rápido (la recompensa esperada se pondera por las probabilidades de cada escenario), pero exige **conocer los estados siguientes y las probabilidades de transición** —el proceso de decisión de Markov (MDP)—. En ajedrez habría que saber qué escenarios surgen al mover un caballo y con qué probabilidad, lo cual depende además del rival. Es muy difícil de calcular.
- **Diferencias temporales (TD)**: se actualiza poco a poco mientras se juega, sin esperar a terminar el episodio. Con una exploración adecuada se puede aprender el espacio, y la actualización parcial de valores ayuda además a guiar la exploración hacia zonas prometedoras.

Entre los extremos caben soluciones intermedias: mirar uno o varios estados siguientes. En el entrenamiento de agentes para Go, DeepMind exploró en profundidad los estados futuros más probables.

La premisa del RL basado en TD es que, aunque no se conozca el MDP, con una política de exploración adecuada se puede aprender implícitamente: el agente aprende la probabilidad de que, al hacer algo, ocurra X o Y, porque lo ha vivido muchas veces. Se sustituye el conocimiento matemático del MDP —que requeriría expertos enumerando escenarios y probabilidades— por algo más de fuerza bruta: dejar jugar al agente. Si el espacio pudiera explorarse por completo, ni siquiera haría falta RL: bastaría con evaluar cada uno de los escenarios finitos.

De estos principios surge el algoritmo más famoso, **Q-learning**, y de él muchos otros.

> **Síntesis:** Montecarlo promedia episodios completos; la programación dinámica converge rápido pero requiere conocer el MDP; TD actualiza paso a paso sin conocerlo. El RL basado en TD sustituye el conocimiento explícito del MDP por exploración y experiencia.

---

## 8. Q-learning: regla de actualización y ejemplo numérico

La tabla Q se actualiza dando un peso $\alpha$ a la nueva observación y $1-\alpha$ a la creencia anterior:

$$Q(s,a) \leftarrow (1-\alpha)\,Q(s,a) + \alpha\left[r + \gamma \max_{a'} Q(s',a')\right]$$

Por ejemplo, si se creía que coger el paraguas valía 100 y se recibe una recompensa de 20, con $\alpha = 0{,}05$ el nuevo valor es $0{,}95 \cdot 100 + 0{,}05 \cdot 20 = 96$.

### Off-policy

Q-learning es **off-policy**: aprende con una política distinta de la que usa para actuar. La política de aprendizaje es *greedy* (siempre aprende sobre la acción que maximiza, el término $\max_{a'}$), mientras que la de actuación explora. La más conocida es **ε-greedy**: con probabilidad ε (p. ej., 5 %) se actúa al azar y con $1-\varepsilon$ se toma la acción que se cree mejor.

### Ejemplo de iteración

Tras 7 partidas, las creencias son: en $s_0$, $Q(s_0,a_0)=45$ y $Q(s_0,a_1)=40$, de modo que $V(s_0)=45$ bajo la política greedy; $V(s_1)=50$, y así sucesivamente. Desde $s_1$ (tras la acción 1) se puede llegar a $s_2$ o a $s_3$ con probabilidades desconocidas; $V(s_3) = 100$.

En la iteración 8, sin descuento ($\gamma=1$) y con $\alpha = 0{,}1$, el agente decide explorar y toma la acción 1 en $s_0$ en lugar de la 0. La transición lo lleva al estado de valor 100 con recompensa inmediata 5:

$$\text{valor observado} = 5 + 100 = 105$$
$$Q(s_0,a_1) \leftarrow 0{,}9 \cdot 40 + 0{,}1 \cdot 105 = 46{,}5$$

Tras una sola iteración ha cambiado la creencia sobre cuál es la mejor acción en $s_0$: ahora $a_1$ (46,5) supera a $a_0$ (45). Se repite el proceso en el siguiente estado y se vuelve a empezar desde el inicio en la partida 9. Si esta vez la transición lleva al estado malo (valor 20), $Q(s_0,a_1)$ volverá a bajar (p. ej., hasta ~39), mientras que los estados no visitados conservan su valor. Así, con muchas iteraciones, los valores convergen.

Los grandes escollos del RL son **definir recompensas** y **construir el entorno**. Si ambos se resuelven bien, se tiene algo muy potente. Para recompensas en bolsa, una base muy simple es la diferencia entre el valor siguiente y el anterior, o el retorno.

> **Síntesis:** Q-learning actualiza $Q(s,a)$ con peso α hacia $r + \gamma \max_{a'}Q(s',a')$. Es off-policy: aprende de forma greedy pero actúa con ε-greedy. Una sola exploración puede cambiar qué acción se considera óptima; los valores convergen tras muchas repeticiones.

---

## 9. SARSA, Expected SARSA, Double Q-learning y la búsqueda de estabilidad

### SARSA

En Q-learning, para actualizar se necesitan cuatro elementos: estado, acción, recompensa y estado siguiente $(s, a, r, s')$. **SARSA** añade un quinto: la acción siguiente efectivamente tomada $a'$ —de ahí el nombre, $(s,a,r,s',a')$—:

$$Q(s,a) \leftarrow (1-\alpha)\,Q(s,a) + \alpha\left[r + \gamma\, Q(s',a')\right]$$

En lugar de usar el valor de la acción que se cree maximizadora, se da un paso más y se usa el valor de la acción realmente tomada. Es un algoritmo **on-policy**: aprende y actúa con la misma política. Con ε-greedy al 95/5, ambos algoritmos son muy parecidos, pero en el 5 % de los casos difieren.

En el entorno del **acantilado** (*cliff walking*), esta pequeña diferencia produce políticas muy distintas. Q-learning aprende el camino óptimo, pegado al borde. SARSA, como incorpora el riesgo de que la exploración le haga caer (gran penalización), aprende a alejarse un poco del precipicio.

### Estabilidad

La ventaja que se busca con SARSA es **estabilidad**, una palabra clave en RL. Los entrenamientos son aleatorios (dependen de las trayectorias y de la exploración) y muy inestables: con la configuración correcta, de diez ejecuciones algunas pueden fallar por completo. Reciben mucho ruido y señales contradictorias (en el acantilado, Q-learning recibe constantemente penalizaciones de $-100$ en un camino que es óptimo). Muchas de las mejoras propuestas en la literatura van precisamente en la dirección de dar estabilidad.

**Expected SARSA** va más allá: en lugar del valor de una acción concreta, usa el valor esperado bajo la política actual. Con una política 50 % greedy y 50 % aleatoria, el valor sería $0{,}5 \cdot (\text{valor de la mejor}) + 0{,}5 \cdot (\text{media del resto})$. Aporta todavía más estabilidad. Podrían probarse otras variantes (la mediana, por ejemplo); las ideas nuevas son bienvenidas.

### Double Q-learning

Considérese un problema muy sencillo: ir a la derecha da 0; ir a la izquierda da una recompensa normal de media $-0{,}1$ y desviación 1. Si al ir a la izquierda la primera muestra es mala ($-0{,}7$), el agente queda sesgado y le cuesta salir de esa creencia; si es buena ($+0{,}4$), empieza a creer que la izquierda es mejor. Incluso un problema tan simple sufre problemas de sesgo.

**Double Q-learning** mantiene dos diccionarios y usa las creencias de uno para evaluar las del otro, reduciendo el sesgo. Muchas variantes consisten en crear dos redes, o una copia de la otra que recibe los pesos periódicamente, siempre en busca de estabilidad. La lista de algoritmos es inmensa, y muchos son prácticamente copias de otros con un parámetro cambiado o una red duplicada.

Más allá del algoritmo elegido, todo el diseño (cómo se configura cada componente) debe orientarse a la estabilidad. Si en supervisado la preocupación es el sobreajuste, en RL lo es la estabilidad.

> **Síntesis:** SARSA usa el valor de la acción realmente tomada (on-policy) y, en el acantilado, aprende un camino más seguro. Expected SARSA usa el valor esperado bajo la política. Double Q-learning usa dos estimadores para reducir sesgo. El concepto clave es la **estabilidad**: los entrenamientos de RL son ruidosos y cada mejora busca suavizarlos.

---

## 10. Material de código y entorno de trabajo

El material de RL del curso (disponible en el Drive) incluye varios algoritmos implementados (Q-learning, SARSA, Expected SARSA, *cliff walking*, *River Swim*, etc.). Para que funcione de forma reproducible se usa **Docker** con *Dev Containers* de Visual Studio Code:

1. Instalar la extensión **Dev Containers** de VS Code.
2. Abrir la carpeta; VS Code detectará la configuración y ofrecerá «Reopen in Container» (o pulsar el indicador de la esquina inferior).
3. La primera construcción tarda (~10 min), porque la imagen de TensorFlow ocupa unos 2 GB.
4. Para visualizar los renderizados de los entornos, lanzar Jupyter Lab con el comando indicado en el README (crea una ventana virtual accesible desde el navegador).

Alternativa sin Docker: crear un entorno virtual e instalar el paquete en modo editable, lo que permite importar directamente los módulos del proyecto sin manipular `sys.path`:

```bash
pip install -e .
```

Nota: la librería **Gym** ha sido sustituida por **Gymnasium**; algunos ejemplos antiguos pueden necesitar adaptación.

> **Síntesis:** El material se ejecuta en un Dev Container de Docker (o en un entorno virtual con `pip install -e .`) y usa Jupyter Lab para visualizar entornos. Gym ha sido reemplazado por Gymnasium.

---

## 11. De lo tabular a la aproximación funcional

Lo visto hasta ahora es **aprendizaje tabular**: un diccionario literal con estados y valores finitos que se modifican directamente. Tiene tres limitaciones:

1. **Espacios infinitos**: con estados continuos (un coche autónomo) no se puede vivir cada estado muchas veces.
2. **Memoria**: no cabe en disco un diccionario de algo infinito.
3. **Generalización**: dos estados muy similares, uno visto y otro nunca visto, pueden tener valores muy distintos y llevar a acciones opuestas. En producción, con vidas en juego, esa filosofía no es aceptable.

La solución es la **aproximación funcional**: en lugar de subir y bajar los valores, se ajustan los **parámetros de un modelo** que produce esos valores. El estado es un vector de características que entra en el modelo, y la salida es lo mismo que antes: un valor por acción. Se mantiene la misma filosofía: si llovía, no se cogió el paraguas y la recompensa fue mala, se ajustan los pesos para que la próxima vez el modelo valore más coger el paraguas en un día lluvioso, y se elige de nuevo la acción que maximiza.

En el **modelo lineal** cada acción tiene su propio vector de coeficientes, como si fueran regresiones distintas:

$$Q(s,a) = \mathbf{w}_a^\top \boldsymbol{\phi}(s)$$

Si para la acción 0 el modelo predice 20 y el valor observado es 30, se ajustan los coeficientes para que la siguiente predicción se acerque (p. ej., a 22). Los modelos lineales son rápidos y una buena primera aproximación; después se puede pasar a redes neuronales profundas para relaciones más complejas. La aplicación a modelos de árboles (ajustar puntos de corte de forma incremental) queda como cuestión abierta.

> **Síntesis:** Lo tabular no escala a espacios infinitos, ni en memoria ni en generalización. La aproximación funcional ajusta los parámetros de un modelo (lineal: un vector de pesos por acción; o una red neuronal) que devuelve los Q-valores, conservando la misma lógica de actualización.

---

## 12. Deep Q-learning: replay buffer, red objetivo y variantes

### Independencia de las observaciones

Al entrenar redes con mini-batches se necesita que las observaciones sean **independientes e idénticamente distribuidas**. Si un día Santander sube toda la sesión y se entrena con las últimas 64 experiencias, todas reflejarán «Santander sube» y la red aprenderá eso. En supervisado esto se resuelve muestreando aleatoriamente 64 observaciones de un millón; si se cogieran solo las que más suben, se introduciría un sesgo grave y sobreajuste.

En RL el reto es que el dataset se construye sobre la marcha mientras se juega. La solución es el **experience replay**: un registro de experiencias del que se muestrean minibatches aleatorios, con experiencias de momentos y partidas distintas.

Pero acumular indefinidamente genera **obsolescencia**: experiencias de políticas antiguas que ya no aportan. El buffer es por tanto una cola **FIFO**: entran experiencias nuevas y salen las más antiguas. Hay un equilibrio entre **independencia** (buffer grande) y **actualidad** (buffer pequeño). Formas de muestrear:

- **Uniforme**: todas las experiencias con la misma probabilidad.
- **Priorizado**: más peso a las experiencias más significativas.
- **Combined experience replay**: 63 uniformes más la última experiencia, para dar siempre un toque de actualidad.

### Red objetivo (*fixed Q-targets*)

Con una sola red, esta elige la acción y a la vez la evalúa: es juez y parte. Se retroalimenta e **infla artificialmente** los valores de las acciones. La solución es crear una **copia** (red objetivo) que evalúa las acciones y se actualiza con menos frecuencia (copia congelada que se refresca cada cierto tiempo), mientras la red primaria aprende continuamente. Hoy es tan común que «DQN» suele referirse ya a esta versión.

### Double DQN

Aplica la misma filosofía al cálculo del objetivo, con una pequeña diferencia respecto a la anterior. Las gráficas de los artículos originales muestran que DQN sobreestimaba mucho el valor de ciertos juegos frente a Double DQN. El sesgo introduce inestabilidad.

En general, no hay un algoritmo mejor que otro, pero los que corrigen sesgos de uno existente suelen funcionar mejor por regla general. Aun así, por la inestabilidad, en otras diez ejecuciones el orden podría invertirse.

### Dueling DQN

Cuando hay muchas acciones muy parecidas, a la red le resulta más fácil discriminar entre ellas en términos de su **ventaja** respecto a una base. Basta con cambiar la estructura de la salida.

Todas estas modificaciones son pequeñas en código pero producen resultados muy distintos. Más allá de los nombres, lo importante es: **estabilidad y sesgos**; cuando un algoritmo introduce «una copia», viene a resolver uno de estos problemas.

> **Síntesis:** DQN necesita observaciones independientes: el replay buffer FIFO equilibra independencia y obsolescencia. La red objetivo evita que una red se evalúe a sí misma e infle valores; Double DQN reduce la sobreestimación; Dueling DQN facilita discriminar acciones parecidas. Todas buscan estabilidad.

---

## 13. Un campo todavía abierto

El aprendizaje por refuerzo existe desde hace mucho, pero hacia 2010, con las redes neuronales y convolucionales, se vio su potencial: juegos como *Breakout* empezaron a resolverse, cuando hasta entonces todo era Q-learning tabular para espacios limitados. Desde entonces la comunidad explotó. DeepMind lideró la vanguardia con publicaciones hasta aproximadamente 2020. Entre 2017 y 2025, el número de artículos de RL presentados en las grandes conferencias de IA ha crecido; hasta hace poco trataban temas como Double DQN, y hoy se orientan más a mejorar los LLM.

Muchos artículos son muy específicos: para un juego nada funciona, pero con un pequeño cambio todo funciona. A menudo se construye un relato a posteriori sobre por qué funciona (como la explicación de por qué SARSA no se cae por el acantilado), pero en muchos casos no se sabe: se ha probado otra recompensa, otro γ, se ha añadido una copia de la red, se ha cambiado el nombre del algoritmo, y resulta que funciona mejor.

La consecuencia es que **las ideas propias son bienvenidas**: a diferencia de las redes convolucionales, muy trilladas, aquí cada caso de uso es muy específico y lo que funciona en uno puede fallar en otro. Por eso el énfasis está en los principios básicos.

> **Síntesis:** El RL resurgió con el deep learning y sigue en plena exploración. Muchos resultados son específicos y empíricos, lo que hace valiosos los principios generales y deja espacio para probar ideas propias.

---

## 14. Diseño de estados

El estado es un **vector de características**, igual que en supervisado. Sus características pueden ser **continuas o discretas** y **privadas** (dependen del agente, como su cartera) **o externas** (públicas). En cuanto hay una característica continua, el espacio de estados es infinito.

### Qué información pasar

La pregunta, que parece obvia y no lo es, es: **¿qué necesitaría un humano para resolver este problema?** Un agente es una externalización de uno mismo; debe recibir más o menos la misma información que necesitaría un operador. Es frecuente ver trabajos con características añadidas sin justificación («por meterle más cosas»).

En **CartPole** (equilibrar un palo sobre un carro, como mantener una escoba en la mano sin alejarse demasiado del punto de partida), el entorno pasa cuatro características: **posición del carro, velocidad del carro, ángulo del palo y velocidad angular**. La gravedad o la longitud del palo son constantes y no hacen falta. Si se elimina una de las cuatro al recibir el estado en cada `step`, al agente le cuesta muchísimo converger a la solución perfecta (500 pasos). Las cuatro no tienen por qué ser exactamente esas —podrían ser transformaciones equivalentes—, pero si falta información y no puede reconstruirse a partir de otras variables, un problema sencillo deja de converger.

Demasiada información también complica el problema por la dimensionalidad, aunque hay técnicas para que el modelo aprenda en qué fijarse.

### Discretización

Problemas continuos como CartPole pueden resolverse con Q-learning tabular **discretizando** (velocidad alta/baja, o 5–10 rangos). El nivel de discretización determina el éxito: con demasiados rangos el espacio es inmenso y no converge; con muy pocos hay demasiado ruido. Con una discretización razonable, incluso Expected SARSA llega a la solución perfecta. A menudo un problema parece continuo pero no necesita serlo.

Recordatorio: **normalizar** las características (no pasar precios en bruto).

> **Síntesis:** El estado debe contener la información que necesitaría un humano, ni más ni menos. En CartPole, quitar una de las cuatro variables impide converger. La discretización es una alternativa válida para problemas continuos si se calibra bien el número de rangos.

---

## 15. Definición del step

En juegos por turnos el step es evidente (una jugada de ajedrez). En otros problemas (*Breakout*, ejecución, inversión) hay que definirlo: **cualquier periodo en el que el agente debería recibir información nueva para decidir**. Los entornos de Gymnasium o los de bolsa ya traen el step predefinido (cada 6 días, cada 6 horas…), pero en un problema propio hay que darle un criterio. En *Breakout*, el juego produce 30 o 60 fotogramas por segundo; quizá 24 basten, o quizá hagan falta 120.

Criterios posibles:

- **Temporal**: cada hora, cada día, cada minuto.
- **Por eventos**: cada vez que se negocia un volumen en el mercado, cada vez que se ejecuta una orden, cada vez que ocurre algo relevante.
- **Combinado**: cada día, salvo que ocurra un evento con ciertas características; o cada vez que pase X, se haga Y o transcurran 5 segundos.

La resolución depende del objetivo: si se invierte a largo plazo, no hace falta cada tick del libro de órdenes. La pregunta es la misma que para un humano: ¿cada cuánto se querría recibir la información?

Hay también un componente computacional: más puntos de actuación es más costoso. Una estrategia útil es **probar primero a menor resolución** (más espacio entre steps) para iterar rápido sobre recompensas o algoritmos y, a medida que la solución se consolida, aumentar la resolución con la esperanza de mejorar.

> **Síntesis:** El step es el intervalo en que el agente debe recibir información nueva; puede ser temporal, por eventos o combinado, según el objetivo. Conviene empezar con baja resolución para iterar rápido y refinarla después.

---

## 16. Acciones: discretas frente a continuas

Hay algoritmos para acciones discretas y para acciones continuas. Algunos producen directamente una acción como salida de una red y usan otra red para evaluarla. Las acciones continuas dan más flexibilidad pero **añaden complejidad y ruido**.

A menudo un problema que parece requerir acciones continuas no las necesita. Girar el volante de un coche autónomo parece continuo, pero depende de cómo se configure el resto: si el step es de un milisegundo, en ese intervalo solo se puede girar un poco. Puede discretizarse en tres acciones: mantener el ángulo, girar un poco a la derecha o girar un poco a la izquierda —exactamente lo que se hacía en *Breakout*—. La concatenación de pequeños giros produce un giro completo.

Los elementos del sistema **interactúan entre sí** (el step condiciona las acciones). Simplificar al máximo es fundamental, porque **la estabilidad viene de simplificar el problema**: acotar las características, las acciones y todo lo posible.

> **Síntesis:** Las acciones continuas añaden flexibilidad pero también complejidad y ruido; muchas veces discretizar (p. ej., izquierda/recto/derecha en cada step) basta. Los componentes interactúan y simplificar es la principal fuente de estabilidad.

---

## 17. Objetivo y recompensas

### Definir el objetivo

En RL no hay etiquetas, hay un objetivo: maximizar la utilidad. Lo primero es **aterrizar el objetivo** con precisión. «Ganar dinero en bolsa» no es un objetivo suficiente: ¿ganar dinero a diario?, ¿con qué riesgo? Si el objetivo está bien aterrizado, las recompensas suelen ser una consecuencia directa; si es más complejo, necesita proxies. El objetivo debe ser:

- **Concreto**: expresable en una fórmula matemática. Los objetivos abstractos (creatividad) son difíciles de evaluar, aunque hoy se abordan con evaluación humana, como en los LLM.
- **Factible**: ¿hay alguien haciéndolo ya? Ganar dinero solo con las medias móviles de 20 y 60 días es dudoso. En cambio, hay brokers que ejecutan órdenes bien siguiendo criterios claros: emular ese comportamiento es factible. Si una persona tiene una estrategia y se le pasa al agente la información que usa (las dos medias móviles) con recompensas que capturen esa estrategia, el agente la aprenderá, porque el objetivo es emular a esa persona, no ganar dinero. Siempre cabe la posibilidad de superarla.

### Validar que la recompensa apunta al objetivo

Hay que comprobar que, cuando aumentan las recompensas, los resultados van en la dirección buscada. Se deben revisar gráficos y comportamientos, comparar episodios buenos y malos y ver cómo se comportaron las recompensas en cada uno. La recompensa debe ser **posible de aprender**.

### Recompensas dispersas frente a *reward shaping*

- **Sparse reward**: en el extremo, una única recompensa al final del episodio. Es más limpia, sencilla y robusta, y refleja el objetivo final. Problemas: es más difícil de aprender por falta de feedback intermedio, y el agente puede alcanzar el objetivo **de una forma no deseada**.
- **Reward shaping**: en el extremo, una recompensa en cada paso.

Ejemplo: si se recompensa llegar de A a B, el agente puede llegar como un pingüino, saltando, arrastrándose o haciendo el pino. Si el objetivo era llegar a B, perfecto; si era caminar como una persona, no. Añadir recompensas para mantener los brazos quietos produce un andar de pingüino; añadir recompensas para mover los brazos de cierta forma es muy difícil de programar y, si se le da demasiado peso, el agente puede olvidarse de llegar a B y quedarse moviendo los brazos en el sitio (**mínimo local**).

Algo análogo ocurre al aprender a cocinar: preparar una hamburguesa y un pescado requieren pasos completamente distintos. Recompensar solo el plato terminado es limpio, pero la exploración hasta llegar ahí es complicada; se pueden dar recompensas intermedias (quitar el envoltorio, etc.). En bolsa, operar Santander no es lo mismo que operar Viscofan: uno es muy líquido y el otro no, y el mercado responde de forma distinta a las acciones del agente.

Imponer condiciones a la recompensa final (recompensar solo si llega a B, solo los pies tocan el suelo y los brazos no se mueven más de cierto ángulo) es posible en principio, pero haría el aprendizaje lentísimo.

Ejemplos ilustrativos:

- **Locomoción con recompensa por avanzar**: con una recompensa muy simple (seguir hacia delante) el agente aprende a correr, esquivar y saltar obstáculos, pero con movimientos de brazos poco naturales, porque en ese entorno no mover los brazos no hace caer.
- **Escondite multiagente**: los agentes recompensados por sobrevivir aprendieron a encerrarse con bloques y a quitar la rampa al rival; nunca resolvieron el juego como se esperaba, pero nunca fueron atrapados.

La preferencia general es **cuanto más sencillo, mejor**: añadir complejidad añade inestabilidad. Hay que empezar con problemas mínimos (dos puntos en un espacio) y escalar progresivamente.

### Magnitud, ponderación y signo

- **Magnitud**: las redes funcionan mejor con recompensas pequeñas (del orden de ±1 frente a ±100).
- **Ponderación de subobjetivos**: si el objetivo combina rentabilidad y riesgo, la ponderación entre ambos es crítica. Una mala calibración produce mínimos locales (agentes que solo mueven los brazos o giran en círculos). Conviene **registrar cuánta recompensa recibe el agente por cada criterio** y calibrar en función del comportamiento observado: si se premia terminar antes y termina demasiado pronto, se verá.
- **Signo e interacción con γ**: en el acantilado no hay recompensa por llegar a la meta, sino $-1$ por cada paso sin llegar. La urgencia ya está en la recompensa y no hace falta γ. Alternativamente: $+50$ al llegar y $-1$ por paso. Con una recompensa final positiva y un γ muy agresivo, el valor de los 50 € se diluye y el comportamiento cambia (por ejemplo, el agente puede preferir alejarse del precipicio). Se puede premiar aciertos, castigar fallos, premiar la ausencia de fallos o castigar la ausencia de aciertos; por lo general es mejor la opción que **produce más señal de forma consistente y menos ruido**.

Ligeras modificaciones producen comportamientos muy distintos, e incluso la misma configuración puede dar entrenamientos muy diferentes: conviene ejecutar varias veces con distintas semillas.

### Reglas deterministas

No todo tiene que basarse en recompensas. Si una parte del problema debe seguir una regla determinista, **se programa directamente**. Por ejemplo, vender todas las posiciones si el mercado cae un 10 %, aunque el agente pudiera haber aprendido que es momento de compra. O, en el acantilado, impedir acciones que acerquen a menos de dos casillas del borde. La decisión puede venir de una red o de un conjunto de reglas, y ambos pueden coexistir; las reglas también ayudan a guiar al agente durante el entrenamiento.

### Experiencia práctica

En un proyecto de algoritmos de ejecución para la bolsa española se lanzaban decenas de experimentos en paralelo (72), cada uno con recompensas y configuraciones distintas, revisando por la mañana su comportamiento. Gran parte de los criterios de esta sesión proceden de esa experiencia de prueba y error. El sistema no llegó a producción por razones de negocio: los brokers preferían soluciones sencillas de grandes operadores a ganar unos pocos puntos básicos.

> **Síntesis:** El objetivo debe ser concreto y factible (emular a quien ya lo hace es factible). Las recompensas dispersas son limpias pero difíciles y pueden llevar a soluciones no deseadas; el *shaping* guía pero puede crear mínimos locales. Usar recompensas pequeñas, registrar cada componente, cuidar el signo y su interacción con γ, probar varias semillas y programar como reglas lo que sea determinista.

---

## 18. Política de exploración

### ε-greedy y su decaimiento

En ε-greedy, con probabilidad $1-\varepsilon$ se ejecuta lo que se cree óptimo y con probabilidad ε se explora. La estrategia clásica es empezar con **ε = 1** (todo exploración) e ir reduciéndolo **conforme mejora el aprendizaje**. Dejar de explorar es dejar de aprender (equivale a pasar a producción), pero no es necesario llegar a 0.

«Mejorar» significa dos cosas: mejorar los resultados y **conocer mejor el espacio** (haber visitado más estados y probado más acciones), aunque los resultados todavía no hayan despegado.

La práctica habitual en notebooks didácticos —fijar 10 000 episodios y reducir ε geométricamente cada episodio hasta un 5 %— es arbitraria: puede reducirse demasiado pronto o demasiado tarde, y el número de episodios es en sí arbitrario. Lo correcto es:

1. **Pausar periódicamente la exploración y evaluar la política** en varios episodios (no en uno, por el componente aleatorio), recopilando recompensas y resultados.
2. Si hay mejora (hacia unos objetivos numéricos definidos), **reducir ε**; si no, mantenerlo alto.
3. Fijar también un **límite temporal** para no dejarlo correr indefinidamente.
4. Guardar **checkpoints**: si el rendimiento empieza a empeorar, se puede volver a un punto anterior, o incluso volver a subir la exploración.

### Exploración ineficiente

Una exploración excesiva y sin dirección también es problemática: con ε muy alto el agente se pierde y da vueltas sobre lo mismo. Además, **la exploración ineficiente hace que la red se sobreajuste a experiencias malas**: un agente cuadrúpedo que explora mucho puede aprender a avanzar boca arriba, y la red converge (y reduce su ritmo de aprendizaje) a esa mala solución, quedándose atascada.

En el caso **tabular** el ruido no es tan grave: la convergencia perfecta está garantizada si todos los estados se visitan un número suficiente de veces. La señal se **propaga hacia atrás**: la primera vez que se alcanza el objetivo, las celdas más próximas reciben información positiva; después, las del siguiente nivel la reciben de esas celdas, y así sucesivamente, hasta que el entrenamiento se vuelve cada vez más limpio. Con redes neuronales, en cambio, los pesos convergen a partir de las experiencias que se les van pasando, y el ruido pesa más.

### Benchmarks y objetivos

Para calibrar la exploración hay que saber **a qué se aspira**: no basta con ver si algo sube o baja, sino a qué distancia se está del objetivo. Referencias posibles:

- Índices de referencia (batir al IBEX 35).
- Otros algoritmos o soluciones clásicas sin machine learning.
- **Viabilidad del proyecto**: si el proyecto necesita mejorar 20 pb para ser viable y no se consiguen, no irá a producción.
- Lo que consiguen personas que ya hacen esa tarea.

Se empieza con objetivos modestos («el triciclo») y se van haciendo más ambiciosos en iteraciones sucesivas.

### Intuición: el mapa de Madrid

Para ir de A a B sin conocer Madrid, al principio ε = 1 y toda la ciudad es susceptible de ser explorada. Si se mantuviera un ε pequeño indefinidamente, también se acabaría explorando todo, pero sin foco. Al reducir ε conforme se conoce el espacio, la exploración se concentra en las zonas de interés (por delante o por detrás del Retiro), lo que ayuda mucho a converger. El coste es que quizá exista un túnel por el sur que conecta directamente y que nunca se descubra.

### Exploración activa

ε-greedy es el método más conocido, pero **no explora activamente** el entorno, y en problemas complejos es insuficiente. En el **River Swim**, el agente empieza en el estado 1 y debe llegar al 6 remontando un río. Ir río abajo siempre funciona; ir río arriba solo avanza con cierta probabilidad (por ejemplo, 35 %), con alta probabilidad se queda en el sitio (60 %) y a veces retrocede. Con una política 100 % aleatoria, llegar una sola vez al final requiere muchísimos pasos; con 8, 10 o 13 estados, la fuerza bruta deja de funcionar incluso con un millón de pasos.

La solución es explorar activamente: llevar un registro de qué acciones se han probado poco o de qué acciones conducen a estados poco visitados, y favorecerlas. Así se recorre el río con facilidad. Técnicas de exploración:

- **Inicialización de valores**: no es lo mismo inicializar con 0, con 1 o con $-1$.
- **Ruido en los pesos o en las salidas** de la red para explorar más.
- **Conteo o pseudo-conteo** de visitas a estados y acciones (en espacios continuos, discretizando).
- **Basadas en el error de predicción**: las situaciones nuevas producen errores grandes, lo que indica novedad.
- **Recompensas intermedias** basadas en conocimiento del entorno.
- **Curriculum learning**: aprender primero subtareas sencillas (desenvolver la hamburguesa) y avanzar progresivamente.
- **Múltiples agentes especializados** o subobjetivos relacionados con el objetivo principal.

La exploración puede ser **condicionada al estado**: si ya se ha pasado muchas veces por la Castellana, se explora menos ahí y más por zonas poco visitadas. La función de exploración es un subsistema en sí mismo, consultado en cada paso, y puede ser aleatoria, basada en reglas o aprendida. La exploración es uno de los mayores escollos del RL, junto con el entorno y las recompensas.

> **Síntesis:** Empezar con ε = 1 y reducirlo en función de evaluaciones periódicas sin exploración (no según un plan fijo), con checkpoints y objetivos numéricos. La exploración ineficiente hace que las redes se sobreajusten a experiencias malas. ε-greedy no explora activamente; en problemas difíciles (River Swim) se necesitan conteos, curiosidad por error, curriculum learning u otras técnicas.

---

## 19. Tasa de aprendizaje α y no estacionariedad

α determina cuánto peso se da a cada nueva observación. Con dos rutas, por delante y por detrás del Retiro, si se cree que por delante es mejor y un día se explora por detrás y se tardan 30 minutos más:

- Con **α muy grande**, esa experiencia tendrá muchísimo peso; el Q-valor de ir por detrás quedará muy negativo y casi nunca se volverá a probar. Pero quizá ese día hubo un accidente (probabilidad del 2 %), y sin accidente la ruta ahorra minutos. Para saberlo hay que haberla recorrido varias veces.
- Con **α muy pequeño**, un descubrimiento muy bueno (el túnel que ahorra dos horas) puede pasar desapercibido, sobre todo si la red ya ha convergido.

El mismo principio se aplica a campañas o experimentos con clientes: no se le da un 100 % de peso al último resultado, sino que se testea repetidamente con experimentos pequeños.

### Problemas no estacionarios

Si un problema es estático, la mejor estimación es la **media simple** de muchas observaciones (medir el peso medio de una clase muestreando un millón de veces). Pero los problemas cambian: la gente entra y sale, come, respira; incluso los que parecen estáticos evolucionan. α funciona como una **media exponencial**: cada observación nueva diluye el peso del pasado.

Por ejemplo, con una creencia de 80 kg y α = 1 %, al observar a alguien de 72 kg:

$$0{,}99 \cdot 80 + 0{,}01 \cdot 72 = 79{,}92 \text{ kg}$$

Si entra un grupo de culturistas, α permite que la media se vaya actualizando hacia la nueva composición de la clase.

Esto es especialmente relevante en RL porque **las propias políticas son no estacionarias**: al principio se toman acciones sin sentido que conviene olvidar para aprender de lo nuevo, en lugar de promediar todo el pasado.

> **Síntesis:** Un α grande sobrerreacciona a eventos puntuales; uno pequeño ignora descubrimientos valiosos. α equivale a una media exponencial que olvida el pasado, adecuada para entornos y políticas no estacionarios.

---

## 20. Calibración del factor de descuento γ

La pregunta «¿0,95 es alto o bajo?» no tiene respuesta en abstracto. Depende de:

- El **impacto temporal de las acciones**: cuanto más alejada en el futuro esté una consecuencia, menor debe ser su peso en la decisión actual. Las acciones cotidianas (beber agua, estar aquí ahora) no se toman pensando en uno mismo a los 80 años; tienen efecto sobre las próximas horas. Sin γ, se tomarían decisiones dando la misma relevancia a recompensas de dentro de décadas que a las inmediatas.
- La **longitud esperada del episodio** y la definición del step.

Como el descuento es exponencial ($\gamma^0, \gamma^1, \gamma^2, \dots$), es útil calcular cuánto pesa una recompensa tras $n$ pasos:

| $n$ pasos | $0{,}95^n$ |
|---|---|
| 50 | ≈ 0,077 |
| 100 | ≈ 0,006 |
| 200 | ≈ 0,00004 |

Con γ = 0,95, lo que ocurra dentro de 200 pasos prácticamente no se tiene en cuenta. Incluso valores aparentemente cercanos a 1 (0,98, 0,99) reducen a la mitad o menos el valor futuro tras unos cientos de pasos.

**Método de calibración**: decidir el horizonte temporal que deben considerar las acciones y traducirlo a número de steps. Si las acciones deben considerar la próxima semana y el step es de un segundo, se calculan los segundos de una semana y se despeja γ. En bolsa, si el horizonte es un año y se quiere que una recompensa a un año valga, por ejemplo, el 97 % (coste del dinero del 3 % anual), entonces:

$$\gamma^{N} = 0{,}97 \quad\Rightarrow\quad \gamma = 0{,}97^{1/N}$$

donde $N$ es el número de steps en un año: no es lo mismo operar a diario que cada minuto; con steps de un minuto, γ debe estar muchísimo más cerca de 1.

Otros factores: el **signo de las recompensas** (con penalización por paso puede no hacer falta γ), si el problema es **episódico o continuo**, si se conoce la duración y si hay recompensas adicionales por terminar antes.

> **Síntesis:** γ se calibra a partir del horizonte que deben considerar las acciones, expresado en steps: $\gamma = (\text{peso deseado})^{1/N}$. Con γ = 0,95 el futuro más allá de ~100–200 pasos es irrelevante. También influyen el signo de las recompensas y el tipo de episodio.

---

## 21. Tamaño, inicialización y priorización del replay buffer

### Tamaño

El buffer equilibra **independencia** (cuanto más grande, experiencias de momentos más distintos) y **obsolescencia** (experiencias de políticas antiguas, con pesos que ya no se parecen a los actuales, o seleccionadas ya muchas veces).

Muchos artículos sobre juegos de Atari usan un buffer de **un millón de experiencias**. El número tiene una lógica: es más fácil pensar en **partidas** que en experiencias. Con 60 steps por segundo, partidas de unos 2,5 minutos:

$$60 \times 60 \times 2{,}5 = 9\,000 \text{ steps por partida}$$
$$9\,000 \times 100 \text{ partidas} = 900\,000 \approx 10^6$$

Un millón de experiencias equivale a unas **100 partidas**: suficientemente reciente y suficientemente independiente, porque al muestrear 64 hay alta probabilidad de que cada una proceda de una partida distinta.

El mismo razonamiento se aplica a otros dominios:

- **Ajedrez**: un episodio termina en jaque mate, tablas o por regla (p. ej., movimientos sin capturas). Se estima cuántos steps dura una partida y se multiplica por las partidas que se quieren conservar (100, 1 000).
- **Bolsa**: el episodio depende del objetivo. En un algoritmo intradía puede ser de 9:00 a 17:30, o hasta alcanzar una condición (un objetivo del 2–3 %). Si los steps son minutos y normalmente se usa el 75 % de la sesión: $0{,}75 \times 8 \text{ h} \times 60 = 360$ steps por episodio; para 100 episodios, unas 36 000 experiencias.
- **Opciones a 6 meses** revisadas cada 3 meses: el step podría ser trimestral, pero quizá con un doble criterio (revaluar ante movimientos fuertes del mercado), o evaluar a diario con objetivo a 3 meses.

La cantidad de datos disponibles también limita: con una serie temporal de 5 años no se puede usar un buffer demasiado grande.

El tamaño también puede **ajustarse dinámicamente**: si la red comete muchos errores de predicción sobre las experiencias muestreadas, son nuevas para ella y conviene ampliar el buffer (200 partidas en vez de 100) para no descartarlas pronto; si los errores son ya muy pequeños, puede reducirse.

### Implementación

El buffer se implementa con una colección específica (una cola doble, `deque`), más eficiente que una lista con `pop(0)`. La eficiencia es crítica porque hay que evaluar muchísimas veces: conviene evitar estructuras lentas (pandas) y preferir estructuras rápidas como diccionarios.

### Inicialización

Al principio el buffer está vacío. Si se juegan 64 pasos y se entrena, las 64 observaciones estarán muy correladas (misma partida, mismo día). Por eso se **rellena antes de empezar a aprender**. Ejemplo: un día en que la media móvil corta está por encima de la larga y el precio sube, entrenar solo con ese día enseñaría 64 veces que esa señal es buena. Lo deseable es mezclar días alcistas, bajistas y laterales con la misma señal, para que la red promedie observaciones independientes.

Fuentes para rellenarlo:

- **Experiencias aleatorias** (el agente actúa al azar sin aprender todavía).
- **Experiencias reales** registradas o generadas por **algoritmos sin IA** ya en producción (algoritmos de ejecución basados en reglas, partidas reales de póker).

No es necesario llenarlo entero. El equilibrio aquí es **independencia frente a ruido**: las experiencias aleatorias tienen mucho ruido, así que basta con un llenado parcial (20–30 partidas) y el agente irá aportando experiencias mejores. Si las experiencias iniciales aportan información (responden a una lógica), se puede llenar más.

Riesgo: el agente tiende a **sobreajustarse al comportamiento con el que se rellenó** el buffer. Si solo se usan partidas de un jugador de póker muy agresivo, el agente aprenderá a ser muy agresivo. La solución es diversificar: incluir jugadores conservadores, múltiples perfiles, o mezclar el algoritmo disponible con algo de aleatoriedad. Del mismo modo, evaluar siempre sobre el S&P 500 desde 1900 como un único episodio no aporta diversidad (siempre sube a largo plazo): conviene variar los puntos de inicio y los contextos.

### Priorización

Muestrear uniformemente es lo más sencillo, pero si el buffer contiene mucho ruido, las pocas experiencias relevantes pueden no seleccionarse nunca, o seleccionarse cuando la red ya ha convergido a un mínimo local.

**Prioritized Experience Replay** (2015) asigna a cada experiencia una probabilidad de ser seleccionada en función del **error** que cometió la red al estimar su valor, modulada por un exponente α: con α = 0 el muestreo es uniforme; con α = 1 la ponderación depende por completo del error.

La idea conecta con **Montezuma's Revenge**, un juego de Atari que durante años nadie resolvía: requiere recorrer unas 20 salas cumpliendo miniobjetivos (subir escaleras, coger una llave, volver a usarla), es decir, mucha exploración. Se resolvió con **recompensas intrínsecas** basadas en el error de predicción: los momentos clave (conseguir una moneda, caer por un precipicio) disparaban el error, que se usaba como recompensa para favorecer la exploración. Curiosamente, ese esquema funcionaba muy bien en ese juego y no en el resto, pero el principio se rescata: priorizar las experiencias que supusieron un antes y un después.

**Combined Experience Replay** (Zhang y Sutton): de las 64 experiencias, 63 se muestrean uniformemente y la última es siempre la más reciente. Este truco tan simple mejora la velocidad de convergencia y la hace **robusta al tamaño del buffer**: es preferible pasarse de largo en tamaño (1 000 partidas en vez de 100), porque el elemento de actualidad corrige el sesgo de tener muchas experiencias obsoletas.

> **Síntesis:** Dimensionar el buffer pensando en partidas (≈100), no en experiencias: en Atari, 1 M ≈ 100 partidas. Rellenarlo parcialmente antes de entrenar, con diversidad, para evitar correlación y sobreajuste a un comportamiento. La priorización por error (PER) y el Combined Experience Replay (63 + la última) mejoran la eficiencia y la robustez.

---

## 22. Construcción del entorno

La mejor referencia para construir un entorno es **Gymnasium** (antes Gym): sus entornos documentan cómo definen estados, recompensas y arquitectura, y son el mejor punto de partida.

### API estándar

```python
obs, info = env.reset()                                   # nueva partida: estado inicial
obs, reward, terminated, truncated, info = env.step(action)
```

`step` evalúa la acción y devuelve: el estado siguiente (un array de características), la recompensa, si el episodio ha terminado y un diccionario de información de depuración (habitualmente vacío). Antes había un único `done`; ahora se divide en dos:

- **`terminated`**: final natural del episodio (el robot aspirador termina de limpiar o se agota la batería).
- **`truncated`**: final forzado por una regla (el robot lleva 5 minutos atascado en una esquina). Si no se corta, el buffer se llenará de experiencias inútiles y el agente aprenderá de ellas.

Hay que definir la **lógica de estos booleanos**: cuándo termina naturalmente el episodio, qué reglas lo truncan, y si en el truncamiento se da o no una recompensa (por ejemplo, penalizar el tiempo perdido). Al igual que en todo lo demás, depende del objetivo: cómo se evaluaría uno mismo si fuera el agente.

### `reset`

Lo más importante de `reset` es que **el estado inicial no tiene por qué ser siempre el mismo**. En ajedrez la posición inicial es fija, pero el rival y las aperturas varían; en bolsa no conviene operar siempre Santander ni empezar siempre a las 9:00 (se puede empezar a las 12:00). `reset` también debe **limpiar** todos los registros internos y **precomputar o cargar** lo necesario para la partida (según el activo o el momento elegidos).

### De lo simple a lo complejo

1. **Sobreajustar a propósito**: entrenar con un solo día y un solo activo. No sirve para producción, pero sí para comprobar que estados, recompensas y configuración están bien. Si ni eso funciona, hay un problema de diseño.
2. Añadir variabilidad: dos días (uno alcista y uno bajista), varios activos.
3. Usar puntos de inicio intermedios, **escenarios de estrés** (empezar en el Covid) o entornos sintéticos en situaciones extremas.

Esto aplica también a cualquier trabajo, incluido el TFM: empezar con algo sencillo que funcione y buscar después la complejidad.

### Olvido catastrófico y lectura del error

El **olvido catastrófico** ocurre cuando el agente, tras mucho entrenamiento, empieza a explorar un camino malo y, por falta de independencia, olvida todo lo aprendido. Para mitigarlo se usan **callbacks y checkpoints** que permitan recuperar versiones buenas.

El error (pérdida) no se interpreta como en supervisado, donde un error cercano a cero indica que se han aprendido las etiquetas. En RL el error informa sobre la **novedad** de las acciones y estados. Un pico de error puede ser algo bueno (se ha encontrado la llave de Montezuma). Un error muy bajo y sin picos puede indicar que el agente ha aprendido… o que ha dejado de explorar y está atascado.

> **Síntesis:** Seguir la API de Gymnasium (`reset`, `step` con `terminated`/`truncated`). Variar el estado inicial, limpiar y precomputar en `reset`. Empezar sobreajustando a un caso mínimo para validar el diseño y escalar progresivamente. Proteger contra el olvido catastrófico con checkpoints y leer el error como señal de novedad, no de convergencia.

---

## 23. Cierre: justificar cada decisión

Todos los componentes —estado, step, acciones, recompensas, γ, exploración, α, buffer, entorno— **interactúan entre sí**, y pequeñas modificaciones producen comportamientos muy distintos. Por eso hay que evitar las **decisiones arbitrarias**: para cada elección (por qué ε-greedy, por qué ese tamaño de buffer, por qué ese γ) debe existir una justificación razonada de sus pros y sus contras. Es lo que se valora en entrevistas técnicas, en los TFM y en el taller.

Para cada componente existen además decenas de artículos sobre cómo ajustarlo, incluso dinámicamente; las ideas propias son bienvenidas. Con tantas dimensiones en juego, tener claros los principios es lo que evita atascarse en el elemento más tonto.

El taller del bloque se centrará en el caso de **algoritmos de ejecución**, que se presenta en la siguiente sesión junto con la aplicación de estos componentes a casos financieros.

> **Síntesis:** Los componentes interactúan y el RL es prueba y error. Cada decisión de diseño debe estar justificada. Los principios (simplicidad, estabilidad, información suficiente, objetivos factibles) son más importantes que los nombres de los algoritmos.
