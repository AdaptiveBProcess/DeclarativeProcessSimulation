# Experimentos de comparación: RULE-GAN, Dynamics y CVAE

Cada enfoque tiene su carpeta con todo lo necesario para generar logs. Lo que
comparten los tres (logs, división entrenamiento/test y reglas) está en `comun/`.

```
experimentos/
  comun/
    preparar_logs_dynamics.py     log y división comunes de los logs de Dynamics
    preparar_logs_cvae.py         log y división comunes de BPIC2012 y Traffic Fines
    preparar_validacion.py        validación (último 20% del train) en los logs de Dynamics
    <log>/log.csv                 (generado, no versionado)
    <log>/split/                  {train,subtrain,val,test}_caseids.txt (versionado)
    <log>/reglas/*.ini            reglas a probar (versionado)
  dynamics/
    descargar_paquete.py          paquete de Zenodo + modelos LSTM publicados
    predictor_corregido.py        corrección B de la regla de aceptación
    generar.py
    modelos/, ejecuciones/        (no versionados)
  rule_gan/
    entrenar.py
    generar.py                    configuración final (último checkpoint, T = 0,5) + rechazo por la regla
    seleccion.py                  evaluación contra la validación (métricas, objetivo)
    buscar_amplia.py              Fase 1a: búsqueda amplia con TPE (corrida en RE y PE)
    buscar_grilla.py              Fase 1b: grilla de 12 configuraciones (corrida en RE y PE)
    busqueda/<log>/<etiqueta>/    ensayos.csv, evaluaciones.csv (versionados)
    modelos/, ejecuciones/        (no versionados; tampoco busqueda/**/modelos/)
  cvae/
    README.md                     cómo obtener el código, la versión usada y el entorno
    requirements_windows.txt
    generar.py                    modelos publicados (BPIC2012, Traffic Fines, Sepsis)
    entrenar.py                   entrena en un log de Dynamics con la etiqueta de una regla
    generar_regla.py              genera con ese modelo; --rechazo descarta lo que no cumple
    repo/, repo_icpm2024/         clon de CVAE y copia en la versión del paper (no versionados)
    datos/, modelos/, ejecuciones/ (no versionados)
  evaluar.py                      métricas por dimensión de todos los enfoques bajo una regla
                                  (definiciones: CLOUD.md 29.17)
  proporcion.py                   proporción de cumplimiento del subtrain (CLOUD.md 29.19)
  evaluar_proporcion.py           métricas con el tamaño del test y la proporción del training,
                                  como CVAE (CLOUD.md 29.19)
  conformidad_estandar.py         CONF y plausibilidad con pm4py y con la semántica estándar
                                  de DECLARE (diagnóstico, CLOUD.md 29.16)
  resultados/<log>/<regla>/       por_corrida.csv, resumen.csv, variantes.csv y
                                  conformidad_estandar.csv (versionados)
```

Las ejecuciones quedan en `<enfoque>/ejecuciones/<log>/<regla>/corrida_XX/`, con el
log generado (`<log>.csv`), la regla usada (`regla.ini`) y `meta.json` (semilla,
modelo, tiempo, número de trazas).

## Entornos

| Enfoque | Entorno conda | Notas |
|---|---|---|
| Dynamics, RULE-GAN | `deep_generator` (Python 3.9, TensorFlow 2.13) | Requiere el submódulo `GenerativeLSTM` inicializado |
| CVAE | `cvae` (Python 3.11, PyTorch 2.0.1) | Ver `cvae/README.md` |

## Pasos (RunningExample, regla r1)

```bash
# 1. Dynamics: paquete de Zenodo, modelos publicados y log/división comunes
python experimentos/dynamics/descargar_paquete.py
python experimentos/comun/preparar_logs_dynamics.py

# 2. Dynamics: generar (sin reentrenar)
python experimentos/dynamics/generar.py --log RunningExample --regla r1_directly_TaskB_TaskC --corridas 5

# 3. RULE-GAN: entrenar la configuración final (la misma en todos los logs) con parada
#    temprana contra la validación, y generar con el mejor checkpoint y T = 0,5
python experimentos/rule_gan/entrenar.py --log RunningExample
python experimentos/rule_gan/generar.py --log RunningExample --regla r1_directly_TaskB_TaskC --modelo <carpeta> --corridas 5

# 4. CVAE (entorno cvae): entrenar con la etiqueta de la regla y generar, sin y con rechazo
python experimentos/cvae/entrenar.py --log RunningExample --regla r1_directly_TaskB_TaskC
python experimentos/cvae/generar_regla.py --log RunningExample --regla r1_directly_TaskB_TaskC --corridas 5
python experimentos/cvae/generar_regla.py --log RunningExample --regla r1_directly_TaskB_TaskC --corridas 5 --rechazo

# 5. Métricas (entorno deep_generator)
python experimentos/evaluar.py --log RunningExample --regla r1_directly_TaskB_TaskC
python experimentos/conformidad_estandar.py --log RunningExample --regla r1_directly_TaskB_TaskC
```

Con el tamaño del test y la proporción del training (CLOUD.md 29.19): los mismos comandos
de generación con `--corridas 10 --proporcion-train`, y después
`python experimentos/evaluar_proporcion.py --log RunningExample --regla r1_directly_TaskB_TaskC`.
Las corridas y los resultados quedan en `<regla>_ptrain/`.

Para BPIC2012 y Traffic Fines, CVAE usa sus modelos publicados:
`python experimentos/cvae/generar.py --dataset bpic2012_a --corridas 3`.

## Selección del modelo RULE-GAN

**Configuración final: la misma para todos los logs** (decisión del 2026-11-28;
`comentarios-cloud/CLOUD.md`, sección 29.14). Es G08 de la grilla, la mejor en conjunto
en RunningExample y PurchasingExample. Se eligió con la validación (el último 20%
cronológico del train; `comun/preparar_validacion.py`); el test no se usó.

| Hiperparámetro | Valor |
|---|---|
| d_model, bloques, cabezas, ff_dim, time2vec_dim | 64, 3, 4, 128, 16 |
| Tasas de Adam (crítico, generador), betas | 1e-4, 2e-4; (0; 0,9) |
| bg_lambda, ct_lambda | 0, 0 (sin pérdidas auxiliares) |
| Dropout, dimensión latente, lote, pasos del crítico, λ del gradient penalty | 0,1; 64; 32; 5; 10 |
| Normalización de tiempos, rp_sim | lognorm, 0,85 |
| Iteraciones | Parada temprana: evaluación en validación cada 100, paciencia 10 evaluaciones, máximo 10.000; se genera con el mejor checkpoint |
| Temperatura de muestreo | 0,5 |

Son los valores por defecto de `rule_gan/entrenar.py` (`HIPERPARAMETROS`, `TEMPERATURA` y
`PARADA_TEMPRANA`), que usa `rule_gan/generar.py`.

**Parada temprana** (CLOUD.md 29.15). RULE-GAN se entrena con el subtrain. En cada
checkpoint (cada 100 iteraciones) genera 5 logs del tamaño de la validación con T = 0,5 y
calcula el objetivo de `seleccion.py`, con cada métrica dividida por la del primer
checkpoint. Para tras 10 checkpoints seguidos sin bajar el mejor objetivo, o a las 10.000
iteraciones, y se genera con el mejor checkpoint (`entrenamiento.json`; la curva queda en
`parada_temprana.csv`). Como la validación decide la parada, no se entrena con el train
completo; CVAE también entrena con el subtrain y para con la validación.
`--sin-parada` entrena 1.000 iteraciones fijas (lo que usan las búsquedas).

Cómo se llegó a la configuración:

1. **Fase 1a: búsqueda amplia** (`buscar_amplia.py`, ya corrida en RunningExample y
   PurchasingExample). TPE con 30 configuraciones distintas por log, sobre el espacio de
   V2–V6. Resultados en `rule_gan/busqueda/<log>/seleccion/`.
2. **Fase 1b: grilla reducida** (`buscar_grilla.py`, corrida en RE y PE). Con los resultados de
   la fase 1a se fijaron los hiperparámetros que dieron el mismo mejor valor en ambos
   logs. Quedan 12 configuraciones y se prueban todas. Las que ya se evaluaron en la
   fase 1a se reutilizan (solo se evalúan las temperaturas que faltan).

```bash
python experimentos/rule_gan/buscar_grilla.py --log RunningExample --plan   # qué se entrena y qué se reutiliza
python experimentos/rule_gan/buscar_grilla.py --log RunningExample
```

   Resultados con el fin de traza corregido en `rule_gan/busqueda/<log>/grilla_fin/`.
3. **Configuración común.** Se toma la configuración con mejor objetivo medio en los
   dos logs (G08: 0,750 en RE y 0,915 en PE) y la temperatura que eligió la validación
   en ambos (0,5). La duración del entrenamiento la decide la parada temprana.

**Hiperparámetros de la grilla:**

| Hiperparámetro | Valores | Motivo |
|---|---|---|
| Cabezas de atención | {2, 4} | La mejor depende del log (RE: 4, PE: 2) |
| ff_dim | {128, 256} | 64 fue la peor en ambos logs |
| Tasas de Adam (crítico, generador) | (1e-4, 2e-4), (1e-4, 1e-4), (4e-4, 1e-4) | Las de V2–V6; iguales, como el valor por defecto de WGAN-GP; crítico más rápido, como en SAGAN |
| d_model | 64 (fijo) | Mejor en ambos logs |
| Bloques | 3 (fijo) | Mejor en RE; empate en PE |
| time2vec_dim | 16 (fijo) | Mejor en ambos logs |
| bg_lambda, ct_lambda | 0 (fijos, sin pérdidas auxiliares) | 0 fue lo mejor en ambos logs; ct_lambda = 1, lo peor |
| Betas de Adam | (0; 0,9) (fijas) | WGAN-GP (Gulrajani et al. 2017) |
| Dropout, dimensión latente, lote, pasos del crítico, λ del gradient penalty | 0,1; 64; 32; 5; 10 (fijos) | Iguales en V2–V6 |
| Iteraciones | 1.000 (fijo), con checkpoints cada 100 | En BPIC2012 no mejoró con más iteraciones (piloto de 5.000) |

**Evaluación de cada configuración** (`seleccion.py`): se elige el checkpoint con T = 1 y
después la temperatura en {0,5; 0,6; 0,7; 0,85; 1,15; 1,3}, con 5 logs generados del
tamaño de la validación. El objetivo es el promedio de RED, CTD, 2GD, frecuencia de
actividades, 1-CONF y diferencia de diversidad, cada una dividida por la de V4 (menor es
mejor).

## Decisiones

- **Log y división comunes.** En los logs de Dynamics se usa exactamente su log
  (sin los eventos artificiales de inicio y fin) y su test publicado: en
  RunningExample, los últimos 107 casos de 540. RULE-GAN y CVAE se entrenan con los
  433 restantes.
- **Reglas.** Las de Dynamics, con su misma sintaxis y `variation = =1` (todas las
  trazas generadas deben cumplir la regla).
- **Número de trazas.** Cada corrida genera tantas trazas como casos de test.
- **Corrección B en Dynamics.** El generador publicado acepta una sola traza por
  proceso cuando se pide el 100% de cumplimiento (8 trazas en una CPU de 8 núcleos;
  su propio paquete muestra 3 o 4). `predictor_corregido.py` corrige solo la regla
  de aceptación; modelo, muestreo y filtro de reglas son los originales. Con
  `--publicado` se corre sin la corrección.
- **Presupuesto de intentos.** 10 veces el número de trazas pedidas, igual en
  Dynamics (corregido), RULE-GAN y CVAE con rechazo. Las tres anotan los intentos en
  `meta.json` (eficiencia).
- **Semántica de la regla.** La secuencia de actividades ordenada por
  `start_timestamp`, con los empates en el orden del log, evaluada con
  `evaluate_condition_list` (`evaluacion.metricas_cambio.cumple_regla`). RULE-GAN y CVAE
  con rechazo aceptan con esa misma función; Dynamics conserva su `evaluate_condition`
  (en las trazas generadas no hay empates de inicio y ambas coinciden).
- **CVAE en los logs de Dynamics.** Su código y sus hiperparámetros del paper; train =
  subtrain y su validación = la validación común (early stopping). Un solo timestamp por
  evento (el de inicio): no genera duraciones ni recursos.
- **Semillas.** Cada corrida fija `random`, `numpy` y `tensorflow` con
  `semilla + corrida - 1`.
- **Métricas de `evaluar.py`** (CLOUD.md 29.17). La fidelidad se mide contra las trazas
  de test que cumplen la regla; la novedad, contra el train.
  - **RED**: la de Chapela-Campa et al., igual a `log_distance_measures` (horas
    enteras desde el inicio del caso). **RED_norm** es la posición del evento dentro
    del ciclo de su traza, en [0, 1].
  - **2GD**: con los bigramas de inicio y fin de traza, como `log_distance_measures`,
    pero comparando proporciones y no conteos. **2GD_sin_bordes** no los incluye.
  - **CONF y plausibilidad**: modelo DECLARE con todas las plantillas que propone
    MINERful, más NotChainSuccession(a, a) para cada actividad (repetición inmediata),
    conservando las que cumple al menos el 90% de las trazas del train con la
    semántica estándar (`evaluacion/declare_estandar.py`, no pm4py). **CONF_nuevas**
    solo usa las trazas generadas que no están en el train.
  - **novedad_validada**: de las trazas nuevas, la fracción que aparece en el test que
    cumple la regla.
  - `seleccion.py` (objetivo de la parada temprana) usa la misma CONF y 2GD con inicio
    y fin desde CLOUD.md 29.18. Los modelos entrenados antes usaban la CONF de pm4py.
