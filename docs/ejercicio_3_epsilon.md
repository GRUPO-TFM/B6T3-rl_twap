# Ejercicio 3 · Epsilon guiado por el aprendizaje

Epsilon deja de depender del número de episodios: cada 20 episodios se mide la política sin exploración y epsilon baja según lo que haya mejorado. Si la política empeora claramente, se vuelve al mejor checkpoint. Sobre el problema del ejercicio 2, la regla llega al mismo agente que el plan fijo (**0,537 pp** en las 150 órdenes, frente a 0,535 pp del ejercicio 2), pero no aporta ventaja: con la exploración del ejercicio 2, el calendario de epsilon apenas importa. Con una exploración al azar sí importa, y ahí la regla se bloquea. [Notebook ejecutado](../ejercicios/ej3_epsilon.ipynb) · [Código](../src/training/ej3.py) · [Guía del ejercicio 2](ejercicio_2_twap.md)

## Guion para la exposición · unos 3 minutos

1. **Qué pide el enunciado (20 s).** Que epsilon no dependa del número de episodios y responder a dos preguntas: cómo sabemos que el agente mejora y cómo se traslada eso a epsilon. Partimos del ejercicio 2 sin tocarlo.
2. **Pregunta 1: cómo medimos la mejora (45 s).** Sección 3 del notebook. Cada 20 episodios, sin exploración, MAE frente a la diagonal en 20 órdenes fijas. Se convierte en un progreso entre no comprar nunca (50 pp) y la mejor política posible (0,52 pp), en escala logarítmica. Enseña la tabla de progreso lineal frente a logarítmico.
3. **Pregunta 2: cómo pasa a epsilon (30 s).** Sección 4. ε = 0,05 + 0,95 · (1 − progreso), con la última evaluación, así que si la política empeora epsilon vuelve a subir. Y la vuelta al mejor checkpoint (sección 5), que es la otra mitad de la receta del profesor.
4. **Resultado principal (30 s).** Sección 7. Las dos reglas llegan al mismo agente; el mejor checkpoint deja todas las semillas entre 0,535 y 0,542 pp.
5. **¿Importa el calendario? (60 s).** Secciones 8 y 9. Con la exploración del ejercicio 2, no: ni un plan cinco veces más rápido ni uno que explora todo el entrenamiento cambian el resultado, porque una acción aleatoria ya es un TWAP con ruido. Con una moneda al 50 %, sí: el plan rápido aprende, el lento casi no y nuestra regla se bloquea en epsilon = 1. Conecta con lo que dijo el profesor: ε-greedy no explora activamente.
6. **Conclusión (15 s).** En este problema pesa más cómo se explora que cuándo. Una regla más robusta tendría que bajar epsilon si la política no mejora tras varias evaluaciones.

## Decisiones

| Decisión | Motivo |
| --- | --- |
| Evaluar sin exploración en 20 órdenes fijas | La recompensa de entrenamiento mezcla aprendizaje y exploración. Con las mismas órdenes, dos evaluaciones son comparables. Son las de la curva del ejercicio 2 |
| Puntuar con el MAE frente a la diagonal | Es el objetivo del ejercicio 2. Se mide sobre todo el horizonte, así que el volumen pendiente ya cuenta |
| Progreso entre no comprar nunca y el TWAP de redondeo | Dos referencias fijas, iguales en todas las semillas. El TWAP de redondeo es la mejor política posible con esta recompensa |
| Escala logarítmica | El error recorre dos órdenes de magnitud. En escala lineal, 5 pp ya sería un 90 % de progreso |
| Usar la última evaluación, no la mejor | Si la política empeora, epsilon vuelve a subir |
| Epsilon mínimo 0,05 | Dejar de explorar es dejar de aprender |
| Volver al mejor checkpoint si el error se duplica dos evaluaciones seguidas | Receta del profesor. Duplicar el error no es ruido, y dos evaluaciones evitan reaccionar a una sola mala |
| Evaluación final en las 150 órdenes del ejercicio 2 | Son distintas de las que deciden epsilon, y comparables con los 0,535 pp del ejercicio 2 |

## Resultados (semillas 0 a 4, 300 episodios)

Con la exploración del ejercicio 2:

| Plan de epsilon | Epsilon medio | Primer episodio al nivel del TWAP | MAE final, mejor checkpoint |
| --- | ---: | ---: | ---: |
| Fijo rápido (mínimo en el episodio 30) | 0,10 | 80 | 0,536 pp |
| Fijo del ejercicio 2 (mínimo en el 150) | 0,29 | 92 | 0,538 pp |
| Fijo lento (mínimo en el 300) | 0,53 | 104 | 0,536 pp |
| Adaptativo | 0,31 | 104 | 0,537 pp |

Con una moneda al 50 % como exploración:

| Plan de epsilon | Semillas que llegan al nivel del TWAP | MAE final, mejor checkpoint |
| --- | ---: | ---: |
| Fijo rápido | 5 de 5 (episodio 124) | 0,536 pp |
| Fijo del ejercicio 2 | 5 de 5 (episodio 192) | 0,535 pp |
| Fijo lento | 2 de 5 (episodio 300) | 0,90 pp |
| Adaptativo | 0 de 5 | 41,7 pp |

La vuelta atrás no se activó en ningún entrenamiento.

## Reproducir

Desde la raíz del repositorio:

```bash
python -m src.training.ej3 --exp todos --workers 2
python -m nbconvert --to notebook --execute --inplace ejercicios/ej3_epsilon.ipynb
```

El primer comando repite los 40 entrenamientos (unos 30–60 minutos según la máquina) y regenera los CSV de [`ejercicios/resultados/ej3/`](../ejercicios/resultados/ej3/). Sin él, el notebook lee los resultados publicados. Igual que en el ejercicio 2, TensorFlow no entrena de forma idéntica en otro hardware.
