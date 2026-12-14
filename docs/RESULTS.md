# Barrido de umbrales: acierto frente a coste

![Acierto frente a coste por decisión](pareto.png)

Para reproducirlo: `python -m eval.sweep --out docs/pareto.png` (semilla 7, 2.000 remuestreos
bootstrap, sin llamadas a la API). Lee las decisiones grabadas de dos ejecuciones independientes de
cada modelo.

## Planteamiento

- Tarea: clasificar una foto como normal o defectuosa (dataset VisA, 4 tipos de objeto).
- Agente barato: Claude Haiku 5.5. Verificador potente: Claude Sonnet 5.5. Mismo prompt (v2),
  imágenes reducidas a 1.000 px y razonamiento desactivado.
- Router: si la probabilidad de defecto (`p_defective`) del agente barato es menor que `lo`, acepta
  «normal»; si es igual o mayor que `hi`, acepta «defectuosa»; entre ambos, escala al verificador.
- 54 pares de umbrales (`lo` x `hi`). Los umbrales se **eligen con 96 imágenes de calibración** y se
  miden en **600 imágenes de evaluación** (300 normales y 300 defectuosas) que no se han usado para
  elegir nada. Los intervalos son bootstrap del 95 % sobre las imágenes.

## Resultados

| Estrategia | Acierto | Coste por 1.000 decisiones | Escaladas |
|---|---|---|---|
| Haiku solo | 78,8 % [75,6 - 81,9] | 0,14 USD | 0 % |
| **Router, lo = 0,2 / hi = 0,5 (elegido en calibración)** | **86,0 % [83,4 - 88,6]** | **0,99 USD** | **30 %** |
| Router, lo = 0,15 / hi = 0,5 | 86,8 % [84,1 - 89,3] | 1,29 USD | 41 % |
| Sonnet solo | 86,6 % [83,8 - 89,3] | 2,87 USD | 100 % |

- El router elegido **cuesta el 35 % de Sonnet solo** y su acierto no se distingue
  estadísticamente del de Sonnet: -0,6 puntos, con un intervalo pareado del 95 % de -2,0 a +0,8.
- Mejora a Haiku solo en **+7,2 puntos** (intervalo de +5,2 a +9,5) por unas 7 veces el coste de
  Haiku, que sigue siendo 3 veces menos que Sonnet.
- Supera a una mezcla al azar: escalar al azar un 30 % de las piezas daría un 81 % de acierto, y el
  router llega al 86 % (+4,9 puntos).

## Recomendación

Usar **lo = 0,2 y hi = 0,5**. La probabilidad del agente barato ordena bien las piezas (AUC de
0,89), pero es demasiado optimista hacia «normal»: se le escapan defectos con `p` en torno a 0,2.
Con un `lo` bajo, cualquier sospecha por pequeña que sea va al verificador, y con `hi = 0,5` el
agente barato conserva los defectos evidentes. Si dejar pasar un defecto es muy caro, se puede bajar
`lo` a 0,15: escala 11 puntos más de las piezas (41 % frente a 30 %) por unos 0,30 USD más por cada
1.000 decisiones, y la diferencia de acierto medida está dentro del ruido.

## Cautelas

- Con 600 imágenes de evaluación y 4 tipos de objeto, los intervalos son de unos ±2,7 puntos: las
  diferencias menores de 3 puntos entre políticas no están demostradas. Muchos pares de umbrales dan
  resultados idénticos, porque hay pocas probabilidades entre 0,5 y 0,6.
- Los umbrales se eligieron con solo 96 imágenes de calibración y la elección no es estable ante
  cambios pequeños.
- El ruido entre ejecuciones es pequeño en agregado (el acierto se movió 0,2 puntos entre dos
  ejecuciones), pero las etiquetas sueltas cambian: un 3,8 % en Haiku y un 1,5 % en Sonnet.
- El mejor acierto absoluto medido es Sonnet solo con el prompt v1 (88,7 %). El router usa los
  resultados del prompt v2; combinar ambos prompts no se ha probado.
- Los costes son precios de lista de la API en USD en el momento del experimento, con los tokens
  medidos en cada llamada.
