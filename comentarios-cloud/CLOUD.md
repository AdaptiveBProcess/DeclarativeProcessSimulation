# CLOUD.md — Bitácora de sesión (rama `gan-module`)

> Contexto persistente para Claude Code sobre el trabajo hecho en esta rama.
> Leer completo al inicio de cada sesión que retome este tema.
> Última actualización: 2026-08-03.
> **LEER PRIMERO §11** — invalida partes de §4/§5/§10: apareció el código real
> de V2-V6 (nunca comiteado, vivía sin commitear en una segunda carpeta local del
> usuario) y cambia el diagnóstico de degradación de métricas.

---

## 1. Qué pasó en esta sesión (resumen ejecutivo)

1. Se recuperó el acceso a la rama `gan-module` (no estaba perdida, solo faltaba
   crearla localmente desde `origin/gan-module`).
2. De paso, se resolvió una fusión (merge) que había quedado a medias en la rama
   `recommended_module`.
3. Se restauraron 4 archivos de `GenerativeGAN/` que habían desaparecido del disco
   (probable interferencia de sincronización de OneDrive).
4. Se hizo un análisis a fondo del pipeline GAN (`dg_training.py` → `dg_prediction.py`)
   contra el código real de la rama, cruzado con una tabla de hiperparámetros de 6
   versiones (V1-V6) que el usuario aportó. **Hallazgo crítico (histórico, ver §10
   para el estado actual)**: el código en el repo
   solo implementaba la arquitectura V1; las versiones V2-V6 (incluida V4, la
   seleccionada) nunca se comitearon — solo existen como configuración documentada.
5. **(2026-08-02)** Se reconstruyó la arquitectura V4 en código (Transformer +
   Time2Vec + WGAN-GP), reemplazando V1. Una revisión de código independiente
   encontró y se corrigió un bug preexistente en el cálculo de CONF (orden de
   argumentos Activation/Target en `evaluacion/metrics.py`). Ver §10 para el detalle
   completo — es la sección más reciente y la que hay que leer primero si se retoma
   este trabajo.

---

## 2. Recuperación de git (contexto, no repetir si ya está resuelto)

- **Rama `gan-module`**: existe en `origin/gan-module` con todo el historial de
  experimentos (`Creacion ambiente GAN`, `Implementar metrica CONF con MINERful +
  pm4py y corregir RED/2GD/CTD`, `desarrollo implementacion`). Se creó localmente con
  `git checkout -b gan-module origin/gan-module` y quedó como rama activa.
- **Merge resuelto en `recommended_module`** (commit `ef5686d`): conflicto entre un
  commit local (`bc05ec5 "ajustes"`) y 3 commits del origin (`2d5ea73`, `d7c7d81`,
  `c7864fa`). Decisiones tomadas:
  - `dg_prediction.py`: se adoptó la versión del origin — vectorización con
    `MultiIndex.isin` en vez de `.apply` fila-por-fila, y **simulación de 4 corridas**
    (ASIS + 3 réplicas TOBE) en vez de una sola corrida.
  - `MINERful/modelo_declarativo_enriquecedio_v2.py`: se adoptó la versión del origin
    (envuelta en `main()`, con `generar_modelo_global()`, y con la selección de mejor
    regla corregida a `Support+Coverage+Confidence` en vez del bug de ordenar
    alfabéticamente). Se mantuvo `RunningExample` como dataset por defecto (preferencia
    del usuario sobre `BPI_Challenge_2012`).
  - Archivos de datos regenerados (`.xes`, `.csv` de MINERful): se resolvieron a la
    versión local, consistente con `RunningExample` como dataset activo.
- **Archivos borrados restaurados**: `GenerativeGAN/__init__.py`,
  `GenerativeGAN/model_prediction/__init__.py`,
  `GenerativeGAN/model_prediction/gan_predictor.py`,
  `GenerativeGAN/model_training/__init__.py` — habían desaparecido físicamente del
  disco (la carpeta del repo está dentro de OneDrive, sospecha de interferencia de
  sincronización). Se restauraron con `git restore` desde el último commit
  (`7e16b3a "desarrollo implementacion"`), sin pérdida de contenido.
- **Nota para el futuro**: si vuelven a aparecer archivos "deleted" en `git status`
  sin que nadie los haya borrado a propósito, sospechar primero de OneDrive antes que
  de una operación de git. Considerar excluir `.git/` de la sincronización de OneDrive.
- Queda pendiente, sin tocar, un conjunto de cambios sueltos **dentro del submódulo
  `GenerativeLSTM`** (en detached HEAD): `dg_predictiction.py`, `dg_training.py`,
  `model_predictor.py` y algunos `.bpmn`/`.csv` de test modificados sin commit. No es
  parte de esta rama ni de este análisis — decidir aparte si se quiere commitear.

---

## 3. Pipeline GAN — cómo funciona realmente (verificado en código)

```
python dg_training.py -m simple_gan
    → GANTrainer (GenerativeGAN/model_training/gan_trainer.py)
    → split cronológico 70/10/20 (train+val para entrenar, test como referencia)
    → entrena generador + discriminador
    → guarda data/1.predicton_models/<NAME>/<run>/  con:
        <log>.h5                       (generador entrenado)
        parameters/model_parameters.json   (model_type: "simple_gan", index_ac, index_rl, scale_args...)
        parameters/test_log.csv
        data/4.simulation_results/<NAME>/metricas/test_split.csv

python dg_prediction.py
    → lee model_parameters.json del último modelo entrenado
    → detecta model_type == "simple_gan" → despacha a _run_gan_pipeline()
    → GANPredictor genera trazas desde ruido, sobre-muestreando (num_cases * 5)
      hasta alcanzar la proporción objetivo de cumplimiento de la regla DECLARE
      (evaluate_condition contra rules.ini)
    → evalúa el log generado contra test_split.csv con evaluacion/evaluator.py
      (RED, CTD, 2GD, CONF) → guarda metricas/metrics_<run_id>.csv
```

Archivos clave:
| Archivo | Rol |
|---|---|
| `dg_training.py::main()` | Entry point de entrenamiento; dispatcher lstm vs gan por `-m` |
| `GenerativeGAN/model_training/gan_trainer.py::GANTrainer` | Split 70/10/20, entrenamiento, export de parámetros |
| `GenerativeGAN/model_training/models/model_simple_gan.py` | Arquitectura generador/discriminador (**V4 desde 2026-08-02** — Transformer+Time2Vec, ver §10) |
| `GenerativeGAN/model_training/samples_creator.py::GANSamplesCreator` | Convierte log a tensor one-hot `(n_traces, max_len, n_ac+n_rl+2)` |
| `dg_prediction.py::main()` | Dispatcher lstm vs gan por `model_type` leído del json |
| `dg_prediction.py::call_predict_gan / _run_gan_pipeline` | Orquesta generación + evaluación GAN |
| `GenerativeGAN/model_prediction/gan_predictor.py::GANPredictor` | Genera trazas, decodifica, filtra por regla DECLARE |
| `evaluacion/metrics.py` | RED, CTD, 2GD, CONF — basado en Graziosi et al. (2024) arXiv:2411.02131 |
| `evaluacion/evaluator.py` | Orquesta `evaluate()` / `evaluate_batch()` sobre las 4 métricas |

**Confirmado**: las 4 métricas (RED, CTD, 2GD, CONF) están implementadas exactamente
como se documentan (EMD/Wasserstein-1 para RED y CTD, TVD para 2GD, conformidad
DECLARE vía MINERful + `pm4py.algo.conformance.declare` para CONF). Esta parte del
pipeline es sólida y confiable.

---

## 4. HALLAZGO CRÍTICO (HISTÓRICO, RESUELTO 2026-08-02 — ver §10) — el código solo implementaba V1, no V4 (la seleccionada)

Comparando el código real de `model_simple_gan.py` contra la tabla de hiperparámetros
del usuario (`matriz-asignaciones(Iteraciones-RULEGAN).csv`, no versionada en el repo,
ver §5 para los valores), coincide **exactamente** con la columna **V1**:
GRU(128)→GRU(64), one-hot (sin embeddings), salida de tiempo `Dense(2, sigmoid)`,
discriminador con salida `Dense(1, sigmoid)`, optimizador `Adam(lr=0.0002, β1=0.5)`,
loss `binary_crossentropy`.

Verificación de que V2-V6 nunca se comitearon:
- `git log --follow -- GenerativeGAN/model_training/models/model_simple_gan.py` →
  un único commit: `8816197 "Creacion ambiente GAN"`. Nunca se modificó después.
- Búsqueda de `WGAN`, `Wasserstein` (como arquitectura), `Time2Vec`,
  `gradient_penalty` en **todos los commits de todas las ramas** (`main`,
  `recommended_module`, `gan-module`, `legacy`, `submodule_creation`): cero
  coincidencias de implementación de modelo. Las únicas coincidencias de
  "Wasserstein" son en `evaluacion/metrics.py` (la métrica EMD de evaluación, no el
  entrenamiento).
- `GANTrainer.__init__` no lee ni conoce `d_model`, `num_heads`, `n_critic`,
  `bg_lambda`, `ct_lambda` — no existe ninguna ruta de código para invocar esas
  variantes aunque se intente vía parámetros.

**Confirmado con el usuario (2026-08-01)**: las versiones V1-V6 nunca se guardaron
como commits separados; se fueron probando localmente y al final se seleccionó **V4**
como la versión final, pero ese código no quedó persistido en git. Lo que sí quedó es
la tabla de configuración completa (ver §5), que es detallada a nivel de capa —
funciona como especificación reproducible aunque el código no exista.

**Lo que falta reconstruir no son hiperparámetros — es arquitectura y bucle de
entrenamiento completos**:

| Componente | V1 (en el repo hoy) | V4 (la seleccionada, por reconstruir) |
|---|---|---|
| Entrenamiento | GAN clásico, `binary_crossentropy`, `train_on_batch` directo | WGAN-GP: pérdida Wasserstein, 5 pasos D por 1 paso G, gradient penalty (`GradientTape` anidados), `@tf.function` |
| Generador/Discriminador | GRU apiladas | Bloques Transformer (Multi-Head Self-Attention, Pre-LN) |
| Representación actividad/rol | One-hot | Proyección densa aprendida (`TimeDistributed(Dense(32, no bias))`) |
| Representación de tiempo | `Dense(2, sigmoid)` escalar | Time2Vec(dim=16) |

**Estado**: reconstrucción de V4 **no implementada aún** — decisión explícita del
usuario de cerrar primero el análisis documental antes de tocar código (2026-08-01).
Cuando se retome, seguir la especificación de §5 (columna V4) como fuente de verdad.

---

## 5. Tabla de hiperparámetros V1-V6 (registro experimental del usuario)

> Fuente: `matriz-asignaciones(Iteraciones-RULEGAN).csv`, aportado por el usuario en
> esta sesión. No existe como archivo en el repo — se transcribe aquí para no perder
> el contexto entre sesiones.

### Resultados (métricas finales por versión)

| Métrica | V1 | V2 | V3 | V4 | V5 | V6 |
|---|---|---|---|---|---|---|
| RED (↓ mejor) | 0.2069 | 0.0712 | 0.0250 | **0.0202** | 0.0323 | 0.0806 |
| CTD segundos (↓ mejor) | 26,073 | 11,621 | 3,107 | **2,093** | 3,976 | 3,412 |
| 2GD (↓ mejor) | 0.8223 | 0.2777 | 0.1512 | 0.1273 | 0.1386 | **0.1169** |
| CONF (↑ mejor) | 42.82% | 71.36% | 83.36% | 87.90% | 85.59% | **90.18%** |
| n_rules (MINERful, soporte≥90%) | 41 | 41 | 41 | 41 | 41 | 41 |

### Arquitectura e hiperparámetros por versión

- **V1**: GAN clásico (no WGAN). GRU. One-hot. Tiempo escalar normalizado.
  `epochs=200, batch=32, latent_dim=100, norm=max, Adam(lr=0.0002, β1=0.5), loss=BCE`.
- **V2**: WGAN-GP (λ=10). Transformer 2 bloques, `d_model=32, heads=2, ff=64`.
  Proyección densa 16 (actividad/rol). Time2Vec(dim=8).
  `latent_dim=64, epochs=500, n_critic=5, batch=32, dropout=0.1,
  Adam D(lr=1e-4,β1=0,β2=0.9), Adam G(lr=2e-4,β1=0,β2=0.9)`.
- **V3**: igual que V2 pero `epochs=1000, num_blocks=3, ff=128, time2vec_dim=16`.
- **V4**: igual que V3 pero `d_model=64, num_heads=4, ff=256`, proyección densa 32.
  **Sin pérdidas auxiliares.**
- **V5**: igual que V4 + pérdidas auxiliares: `bg_lambda=5.0` (MSE bigrama
  generado vs. train), `ct_lambda=1.0` (`|CT_gen − CT_train|`).
  `L_G = L_adv + 5.0·MSE(bigrama_gen, bigrama_train) + 1.0·|CT_gen − CT_train|`.
- **V6**: igual que V5 pero con pesos auxiliares reducidos ~100x/10x:
  `bg_lambda=0.05, ct_lambda=0.1`.
  `L_G = L_adv + 0.05·MSE(bigrama_gen, bigrama_train) + 0.10·|CT_gen − CT_train|`.

Arquitectura generador V4-V6 (idéntica salvo pérdida auxiliar):
```
z(64) → Dense(seq×64, relu) → Reshape(seq,64) → +Pos.Encoding
   → TransformerBlock×3 [d=64, h=4, ff=256]
   → Dense(n_ac, softmax) | Dense(n_rl, softmax) | Dense(2, sigmoid)
   → Concat → (seq, n_ac + n_rl + 2)
```
Discriminador V4-V6:
```
traza(seq, n_ac+n_rl+2)
  → [:n_cat] TimeDistributed Dense(32)   → cat_proj(seq,32)
  → [-2]     Time2Vec(16)                → dur_enc(seq,16)
  → [-1]     Time2Vec(16)                → wait_enc(seq,16)
  → Concat → Dense(64) → +Pos.Encoding
  → TransformerBlock×3 [d=64, h=4, ff=256]
  → GlobalAvgPool → Dense(64, relu) → Dense(1)  [score Wasserstein]
```

Entrenamiento (V2-V6): split cronológico 70/10/20; 5 pasos D por cada paso G;
gradient penalty con `GradientTape` anidados; `@tf.function` para grafo compilado;
métricas evaluadas entre log generado y split de test.

Entrenamiento/características V1: train 378 (70%), val 54 (10%, no usado), test 108
(20%); proporción de la regla en train: 77.25% (292/378).

---

## 6. Análisis de tendencias (hallazgo propio, a partir de la tabla de §5)

- **V1→V2 es el salto más grande**: cambiar GAN clásico/GRU por WGAN-GP/Transformer/
  Time2Vec mejora las 4 métricas 55-66% de una sola vez. Es la decisión arquitectónica
  que más pesa de toda la evolución.
- **V2→V4**: aumentar capacidad (más bloques, más cabezas de atención, `d_model`
  mayor) y más epochs (500→1000) sigue mejorando las 4 métricas monótonamente.
  **V4 es el óptimo en RED (0.0202) y CTD (2,093s)**.
- **V4→V5** (pérdidas auxiliares con pesos altos `bg_lambda=5.0, ct_lambda=1.0`):
  **empeora las 4 métricas simultáneamente** respecto a V4. Evidencia de que forzar
  el ajuste de bigramas/tiempo de ciclo compite con la fidelidad de posición relativa
  de eventos (RED) y de tiempo de ciclo (CTD) — hay una tensión real entre
  conformidad de flujo de control y fidelidad temporal fina.
- **V5→V6** (mismos pesos reducidos 100x/10x): recupera CONF (90.18%, el mejor de
  toda la tabla) y 2GD (0.1169, el mejor), pero RED y CTD siguen peor que V4.
- **Conclusión**: elegir V4 como versión final es coherente con los datos — es el
  punto de mejor fidelidad temporal (RED/CTD) sin la penalización que introducen las
  pérdidas auxiliares. V6 sería la alternativa si el criterio prioritario fuera
  conformidad DECLARE (CONF) por encima de fidelidad temporal.

---

## 7. Gap metodológico abierto — "trazas más diversas" / comportamiento no visto

Ninguna de las 4 métricas (RED/CTD/2GD/CONF) mide diversidad o novedad — miden
**fidelidad distribucional** al log de referencia. Un generador que memoriza
perfectamente el log de entrenamiento puntuaría excelente en las 4 sin generar una
sola traza nueva.

Verificado en `GenerativeGAN/model_prediction/gan_predictor.py`: no existe ningún
filtro que compare una traza generada contra las variantes ya presentes en el log
original para confirmar que representa comportamiento no visto. La propiedad es
plausible por diseño (se genera desde ruido, no por replay), pero **no está medida
ni verificada en ningún punto del pipeline actual**.

**Pendiente**: diseñar una métrica de novedad/diversidad si se quiere sostener esa
afirmación con evidencia (ver opción descartada en AskUserQuestion de esta sesión —
el usuario prefirió cerrar el análisis antes de abordarlo).

---

## 8. Próximos pasos

1. [x] **Reconstruir V4 en código** — hecho 2026-08-02, ver §10.
2. **Diseñar métrica de novedad/diversidad** (§7) si se va a defender la afirmación
   de "comportamiento no visto" con evidencia, no solo por diseño arquitectónico.
   Sigue pendiente.
3. Decidir qué hacer con los cambios sueltos del submódulo `GenerativeLSTM` (§2,
   detached HEAD, sin commit) — no bloquea lo anterior pero sigue pendiente.
4. **(nuevo, 2026-08-02)** Ejecutar `dg_training.py -m simple_gan` +
   `dg_prediction.py` con `RunningExample.csv` en el venv `deep_generator` — ver §10
   para los comandos exactos y qué revisar en los resultados antes de dar la corrida
   por buena.
5. **(nuevo, 2026-08-02)** Verificar con una prueba sintética de 15 minutos que el
   fix de Activation/Target en `evaluacion/metrics.py` (§10) da el resultado correcto
   para al menos una regla de la familia Precedence y una de Response/Succession con
   una traza de ejemplo construida a mano — el fix se razonó y se verificó contra el
   código fuente de pm4py y contra datos reales del repo, pero no se pudo *ejecutar*
   (pm4py no está instalado en el entorno de herramientas de Claude Code).

---

## 9. Convenciones para Claude Code en esta rama

- Este archivo (`comentarios-cloud/CLOUD.md`) es específico de la rama `gan-module` /
  el trabajo del pipeline GAN. Es distinto de `CLAUDE.md` en la raíz del repo, que
  documenta el Paper 1 (GENESIS, política declarativa) — no mezclar contexto de
  ambos temas aunque compartan el mismo repositorio físico.
- No inventar valores de hiperparámetros de V2-V6: usar únicamente los de §5. Si se
  necesita un valor no listado ahí, marcarlo `POR CONFIRMAR` y preguntar.
- Al reconstruir V4, verificar contra la tabla de §5 capa por capa antes de dar por
  válida la implementación — es la única fuente de verdad disponible dado que el
  código original no existe.
- Mantener este archivo actualizado: al completar un punto de §8, marcarlo hecho y
  anotar el hallazgo, igual que se hace en `CLAUDE.md`.

---

## 10. Etapa 1 completada — reconstrucción de V4 y verificación (sesión 2026-08-02)

### 10.1 Qué se implementó

Se reemplazó la arquitectura V1 (GRU + one-hot + BCE) por V4 (Transformer +
Time2Vec + WGAN-GP), siguiendo exactamente la especificación de §5. Archivos
modificados:

| Archivo | Cambio |
|---|---|
| `GenerativeGAN/model_training/models/model_simple_gan.py` | Reescritura completa: capas `Time2Vec`, `PositionalEncoding`, `TransformerBlock` (Pre-LN); `build_generator`/`build_discriminator` con `d_model=64, num_heads=4, ff_dim=256, num_blocks=3`; discriminador termina en `Dense(1)` sin activación (score Wasserstein, no sigmoid). Exporta `CUSTOM_OBJECTS` para serialización. |
| `GenerativeGAN/model_training/gan_trainer.py` | `__init__` lee los nuevos hiperparámetros (defaults V4). `_train_gan` reescrito como bucle WGAN-GP manual: `n_critic=5` pasos de discriminador por 1 de generador, gradient penalty vía `GradientTape` anidado (sin `@tf.function` en la función de penalty para no romper el nesting), Adam D/G separados con los lr/betas de la tabla, **sin** pérdidas auxiliares de bigrama/cycle-time (eso es V5/V6). Se agregó `checkpoint_every=100` — guarda el generador cada 100 epochs en `<output_path>/checkpoints/`. |
| `dg_training.py` | Cuando `model_family == 'simple_gan'`, sobreescribe `epochs=1000, latent_dim=64` y agrega los hiperparámetros de arquitectura V4. |
| `GenerativeGAN/model_prediction/gan_predictor.py` | `load_model` ahora registra `CUSTOM_OBJECTS` del módulo de arquitectura — sin esto, cargar un `.h5` de V4 fallaría porque Keras no reconocería las capas custom. |

**No se tocó** (confirmado compatible): `samples_creator.py`, `dg_prediction.py`
(fuera del punto anterior), `evaluacion/evaluator.py`.

### 10.2 Revisión independiente (etapa 4) — resultado

Se lanzó un agente sin contexto previo de la implementación para revisar la
arquitectura V4 y las métricas RED/CTD/2GD/CONF desde cero. Resultado:

**Arquitectura V4 — confirmada correcta**, incluido el punto más delicado
técnicamente: el nesting de `GradientTape` para el gradient penalty (si estuviera
mal, entrenaría sin errores pero con el gradiente del penalty desconectado — bug
silencioso grave). Encontró y se corrigieron 2 detalles menores:
- Faltaba `use_bias=False` en la proyección categórica del discriminador (`cat_proj`).
- `dropout` no se propagaba desde `GANTrainer` hasta `build_discriminator` (el
  generador sí lo recibía, el discriminador se quedaba en el default de la clase).

**Métricas RED/CTD/2GD — confirmadas correctas** matemáticamente (EMD/Wasserstein-1,
TVD como equivalente exacto del EMD categórico, agregación por caso sin mezclar
trazas).

### 10.3 Bug encontrado y corregido en CONF (código preexistente, `evaluacion/metrics.py`)

El agente marcó como sospechoso (confianza moderada, no pudo ejecutar pm4py) que
`_REVERSE_ARGS = {"altsuccession", "chainsuccession"}` invertía el orden de
argumentos solo para esas 2 plantillas al construir el modelo pm4py desde las reglas
de MINERful.

**Verificación propia, en dos pasos:**
1. Confirmé contra el código fuente real de pm4py (`classic.py::__check_alt_succession`
   / `__check_chain_succession`, vía fetch a GitHub) que pm4py usa un orden **uniforme**
   `(act_couple[0]=activación, act_couple[1]=target)` para TODAS las plantillas
   binarias, sin excepción para alt/chain-succession — descarta la hipótesis original
   de "pm4py tiene semántica invertida para estas 2 plantillas".
2. Pero al releer los CSV de MINERful que ya habíamos visto en esta sesión
   (`modelo_descubierto_peor.csv`, ambas versiones HEAD/origin del merge de
   `recommended_module`), encontré el problema real: **el string `Constraint` de
   MINERful no tiene orden consistente entre familias de plantillas**. Ejemplo real
   del propio repo: `'Precedence(A_SUBMITTED, A_DECLINED)'` con columnas
   `Activation='[A_DECLINED]'`, `Target='[A_SUBMITTED]'` — el primer argumento del
   string es el **target**, no la activación. La familia `Response`/`Succession` sí
   escribe activación-primero (`'Response(A_PARTLYSUBMITTED, A_DECLINED)'` →
   `Activation=[A_PARTLYSUBMITTED]`). El bug real no era "2 plantillas invertidas" —
   era "el código nunca debió parsear el string `Constraint` por posición; MINERful ya
   entrega columnas `Activation`/`Target` sin ambigüedad y el código las ignoraba".

**Fix aplicado**: `_minerful_to_pm4py_model` ahora lee `Activation`/`Target`
directamente (con fallback al parseo posicional del string, sin inversión especial,
si esas columnas no existieran). Se eliminó `_REVERSE_ARGS`.

**Impacto**: cualquier corrida anterior que haya reportado CONF con reglas de la
familia `Precedence` en el conjunto filtrado (soporte≥90%) tiene un CONF
potencialmente sesgado — no confiar en números de CONF calculados antes de este fix
sin volver a correrlos.

**Sigue pendiente** (§8 punto 5): verificación por ejecución real con pm4py — el
razonamiento está verificado contra fuente y contra datos reales del repo, pero ni el
agente revisor ni Claude Code pudieron ejecutar pm4py en este entorno.

### 10.4 Cómo ejecutar (etapa 2 — la corre el usuario, no Claude Code)

Claude Code no tiene TensorFlow/pm4py en su entorno de herramientas — el usuario
ejecuta manualmente en el venv `deep_generator`:

```bash
python dg_training.py -m simple_gan
python dg_prediction.py
```

Ambos ya apuntan a `RunningExample.csv` por defecto. Salidas esperadas:
- `data/1.predicton_models/RunningExample/<run_id>/RunningExample.h5` (generador) +
  `checkpoints/generator_epoch0100.h5`, `...0200.h5`, etc.
- `data/1.predicton_models/RunningExample/<run_id>/parameters/model_parameters.json`
  (incluye ahora `d_model`, `num_heads`, `n_critic`, `gp_lambda`, etc. — documentación,
  no se usan en inferencia).
- `data/4.simulation_results/RunningExample/metricas/metrics_<run_id>.csv` con RED,
  CTD, 2GD, CONF (etapa 3 — ya integrada, no requiere paso manual aparte).

Con 1000 epochs, `n_critic=5` y ~378 trazas de train (70% de 540), el entrenamiento
en CPU debería tomar de minutos a un par de horas — no se ha medido el tiempo real
porque Claude Code no puede ejecutar esta corrida.

---

## 11. GIRO IMPORTANTE (sesión 2026-08-03) — apareció el código real de V2-V6, y el diagnóstico de "degradación" cambia por completo

### 11.1 Contexto: dos carpetas locales del mismo repo

El usuario trabaja con **dos clones locales** del mismo remoto:
- `C:\Users\Diego\OneDrive\Documents\GitHub\...` — donde Claude Code opera (sincronizada
  con OneDrive; ya vimos en §2 que esto causa interferencia con `.git`).
- `C:\Users\Diego\Documents\GitHub\...` — **sin OneDrive**, donde el usuario ejecuta
  manualmente `dg_training.py`/`dg_prediction.py` en el venv `deep_generator` y
  normalmente comitea desde ahí.

El 2026-08-03 se descubrió que la segunda carpeta tenía **~1.480 líneas de trabajo sin
comitear desde julio 2026**, nunca sincronizadas con `origin` ni con la carpeta de
OneDrive. Eso invalida el hallazgo de §4 ("V2-V6 nunca se guardaron en ningún commit")
en su interpretación literal — sí existían, solo que nunca llegaron a git.

### 11.2 Qué había ahí — el V4 real

- `GenerativeGAN/model_training/gan_trainer_v2.py` (`GANTrainerV2`, Jul 8) +
  `GenerativeGAN/model_training/models/model_wgan_transformer.py` (Jul 6): Transformer +
  Time2Vec + WGAN-GP real, **con soporte para las pérdidas auxiliares de bigrama/cycle-time**
  (`bg_lambda`/`ct_lambda`, con relajación suave vía softmax — detalle de implementación
  que no estaba en la tabla de hiperparámetros). Confirmado como la fuente real de la
  tabla V1-V6: `dg_training.py` (esa carpeta) tenía el comentario textual
  `# Configuracion v4 CPU — mejor iteracion (RED=0.020, CTD=2093s, CONF=87.90%)` con
  exactamente los hiperparámetros de §5.
- `dg_prediction.py` mejorado: `_run_gan_pipeline` ahora corre **10 réplicas** de
  generación y guarda `metrics_runs_<run_id>.csv` + `metrics_summary_<run_id>.csv`
  (media/std/min/max) — así es como se produce la tabla que reporta el usuario.
- `GenerativeGAN/model_prediction/gan_predictor.py` mejorado: generación en batch (32
  trazas por llamada al modelo, antes era una por una), guardas NaN/Inf en el
  reescalado, y carga por `SavedModel` (directorio) en vez de `.h5` — diseñado a
  propósito para no necesitar registrar `custom_objects`.
- `evaluacion/metrics.py`: **redefine RED** — de posición temporal relativa (escala
  [0,1], la que verificamos en §10) a posición **ordinal** `(índice/longitud)*100`
  (escala [0,100]). Métrica distinta, no comparable numéricamente con la que dejamos
  en gan-module. **No se pudo confirmar con cuál definición se obtuvo el RED=0.020 de
  referencia** — es una pregunta abierta, ver §11.5.
- El bug de CONF (`Activation`/`Target`, §10.3) **no estaba corregido aquí tampoco** —
  confirmado que es una mejora genuina, independiente de cuál arquitectura se use.

### 11.3 El verdadero diagnóstico de la "degradación" reportada

El usuario compartió métricas (RED=0,686, CTD=791h, 2GD=0,964, CONF=56,15%) pidiendo
diagnosticar por qué eran peores que el V4 de referencia. El diagnóstico inicial
(§10, basado en el log de consola `[GAN] epoch 0000/200 | D: 0.6927...`) identificó
correctamente que corrió la arquitectura V1 vieja, no V4. Pero investigando el
`model_parameters.json` real de esa corrida (`data/1.predicton_models/bpic2012_a/
20260802_.../parameters/model_parameters.json`) aparecieron **dos problemas más**,
independientes de cuál arquitectura se use:

1. **Dataset distinto al de referencia**: la corrida fue sobre **BPI Challenge 2012**
   (`model_type=simple_gan`, actividades `A_ACCEPTED-COMPLETE`, `W_Afhandelen leads-...`),
   no sobre `RunningExample`. Comparar el CTD de esa corrida contra el CTD=2093s de la
   tabla no es válido — son procesos con escalas de tiempo completamente distintas
   (BPIC2012 AS-IS tiene cycle time real de ~78 días según el `CLAUDE.md` del Paper 1).
2. **Bug de preprocesamiento específico de `bpic2012_a`**: `scale_args.dur.max_value=0.0`
   en ese `model_parameters.json`. Con `norm_method=max`, `_rescale()` multiplica por
   `max_value` — si es 0, **toda duración generada se reescala a 0 segundos**,
   sin importar qué tan bien entrenado esté el generador. Y `wait.max_value≈102,8 días`
   con `max_trace_size=175` explica por sí solo un CTD del orden de cientos de horas,
   sin necesidad de invocar mode collapse.
3. Ningún archivo de métricas guardado en disco (`metrics_summary_20260715_040225.csv`,
   `..._085024.csv`, `..._20260802_135044.csv` — este último es el que coincide con lo
   que reportó el usuario) tiene un RED cercano a 0,020. El origen exacto del número de
   referencia de la tabla sigue sin confirmarse en un artefacto guardado.

**Conclusión: no hay evidencia de que V4 sea peor que V1. La comparación que se hizo
no era válida — arquitectura, dataset, y una escala de normalización rota, los tres a
la vez.**

### 11.4 Qué se hizo para reconciliar (mecánica de git, para referencia futura)

1. Commit de resguardo en la carpeta sin OneDrive (`e7d690a`) con todo lo no
   comiteado, **antes** de traer nada de `origin` — para no arriesgar perder ese
   trabajo si el merge salía mal.
2. `git fetch` + `git merge origin/gan-module`. Auto-merge limpio en `dg_training.py`
   y `evaluacion/metrics.py`; conflicto real solo en `gan_predictor.py`.
3. El conflicto de `gan_predictor.py` **no se resolvió "eligiendo un lado"**: mi
   `model_simple_gan.py` y su `model_wgan_transformer.py` cada uno define su propia
   clase `Time2Vec`/`TransformerBlock` con firmas distintas (`dim` vs `output_dim`).
   Registrarlas juntas bajo la misma clave de `custom_objects` haría que una
   sobreescribiera a la otra. Se resolvió separando por **formato de guardado**:
   `SavedModel` (directorio, `GANTrainerV2`/`transformer_wgan`) → sin `custom_objects`
   (como se diseñó originalmente); `.h5` (`GANTrainer`/`simple_gan`) → con las
   `CUSTOM_OBJECTS` de `model_simple_gan.py`.
4. Merge commit `c81f8e8`, pusheado a `origin/gan-module`.
5. Dataset realineado a `RunningExample` en los 3 scripts que estaban desincronizados
   entre sí (`dg_training.py` tenía `bpic2012_a.csv`, `dg_prediction.py` también,
   `dg_boxplot.py` ya tenía `RunningExample` hardcodeado).
6. Carpeta de OneDrive actualizada por fast-forward al mismo commit — las dos carpetas
   locales y `origin/gan-module` quedan sincronizadas en `c81f8e8`.

**No se borró ni descartó nada** — `model_simple_gan.py`/`gan_trainer.py` (mi
reconstrucción V4 bajo `simple_gan`) quedan como ruta secundaria sin usar; la ruta
recomendada de aquí en adelante es `GANTrainerV2`/`transformer_wgan`.

### 11.5 Pendientes abiertos

1. **Confirmar el origen del RED=0,020 de referencia** — ¿con la definición temporal
   (0-1) o la ordinal (0-100)? Ninguna corrida guardada en disco lo aclara. Si
   aparece un artefacto viejo (notebook, captura de consola) que lo confirme, hay que
   actualizar este archivo.
2. **Reentrenar sobre `RunningExample` con `GANTrainerV2`** ahora que todo está
   alineado: `python dg_training.py -m transformer_wgan` (usa las mismas
   configuraciones "V4 CPU" ya hardcodeadas en el bloque `elif model_family ==
   'transformer_wgan':` de `dg_training.py`) seguido de `python dg_prediction.py`.
   Esta sí sería una comparación válida contra la tabla de §5.
3. El bug de `dur.max_value=0.0` es específico del preprocesamiento de `bpic2012_a`
   — no bloquea el punto 2 (que es sobre RunningExample), pero queda pendiente si
   más adelante se retoma BPIC2012 como dataset objetivo.
4. Mismos pendientes de §8 que seguían abiertos: métrica de novedad/diversidad,
   verificación por ejecución real del fix de CONF (§10.3), submódulo `GenerativeLSTM`
   sin commitear.

---

## 12. Cambio de flujo de trabajo — Documents es ahora el repo principal (2026-08-03)

**A partir de ahora, Claude Code trabaja sobre
`C:\Users\Diego\Documents\GitHub\Asistencia-graduada\Declarative_final\DeclarativeProcessSimulation`
(sin OneDrive), no sobre la copia de OneDrive.** La copia de OneDrive sigue existiendo
y sincronizada con `origin/gan-module` (por si se necesita consultar), pero ya no es
donde se hacen cambios activos — evita repetir la mecánica de reconciliación de §11.

### 12.1 Primer resultado real de `GANTrainerV2` sobre `RunningExample`

El usuario corrió `python dg_training.py -m transformer_wgan` +
`python dg_prediction.py` (10 réplicas, resumen automático) ya con el dataset
correctamente alineado. Resultado:

| Métrica | Referencia V4 (tabla §5) | Corrida real (media, 10 réplicas) | Lectura |
|---|---|---|---|
| CTD | 2.093 s (0,58 h) | 1.893 s (0,53 h) | Prácticamente igual, incluso mejor |
| 2GD | 0,1273 | 0,1325 | Prácticamente igual |
| RED | 0,0202 (escala **[0,1]**, definición temporal — ver §11.2) | 2,71 (escala **[0,100]**, definición ordinal actual) | **Escalas distintas, no comparables directamente** — normalizando ambas a "% de discrepancia posicional" (0,0202→2,02% vs 2,71→2,71%), son magnitudes muy similares. No hay evidencia de degradación real. |
| CONF | 87,90% | 48,7% (std=0,24pp entre las 10 réplicas — muy estable) | **Único resultado que sí preocupa** — ver §12.2 |

**Conclusión parcial**: 3 de 4 métricas confirman que el pipeline (dataset +
`GANTrainerV2`) está funcionando correctamente y a la altura de la referencia. CONF
es la excepción y requiere diagnóstico aparte antes de sacar conclusiones sobre la
calidad del generador.

### 12.2 CONF bajo — hipótesis y verificación en curso

Argumento a favor de sospechar del **cálculo** de CONF (no del generador): 2GD (que
depende de la misma estructura de orden de actividades en la que se basan la mayoría
de plantillas DECLARE) está casi calcado a la referencia. Sería raro que el generador
capture bien la estructura de bigramas pero falle drásticamente en conformidad de
reglas derivadas de esa misma estructura.

**Diagnóstico propuesto y en curso**: self-check de CONF — comparar
`test_split.csv` contra sí mismo. Como las reglas se minan exigiendo soporte≥90%
sobre ese mismo log, el resultado debería acercarse a ~90%+ casi por construcción.
Si sale bajo también, confirma un problema en el cálculo (posiblemente relacionado
con el fix de `Activation`/`Target` de §10.3, o algo distinto); si sale cerca de 90%,
el 48,7% del GAN es un resultado real del generador a investigar por otro lado.

Script: `verificar_conf_selfcheck.py` (raíz del repo, en la carpeta de Documents —
no comitear la copia de OneDrive si reaparece). Ejecutar con:
```
python verificar_conf_selfcheck.py
```
**Estado: RESUELTO — ver §13.**

---

## 13. CONF corregido (confirmado por ejecución) y RED revertido a la definición correcta (2026-08-03)

### 13.1 Self-check de CONF — bug real confirmado y corregido

El self-check (`test_split.csv` contra sí mismo) dio **48,78%**, matemáticamente
imposible si MINERful y pm4py estuvieran de acuerdo (`dev_fitness` es fraccional;
promediar 41 reglas todas con soporte≥90% individual no puede dar <90%). Se creó
`diagnostico_conf_por_regla.py` para aislar la causa regla por regla — resultado
(datos reales, no hipótesis):

| Familia | Ejemplo | Gap MINERful vs. pm4py |
|---|---|---|
| `response`, `altresponse`, `chainresponse`, `coexistence` | — | 0% (perfecto) |
| `precedence`, `altprecedence`, `chainprecedence`, `succession`, `altsuccession`, `chainsuccession` | `altprecedence('EVENT 7 END','EVENT 1 START')` | **100%** en las 20 reglas de esta familia |
| `init` | `('nan', 'EVENT 1 START')` | 100% (bug distinto) |

**Causa raíz (familia Precedence)**: MINERful usa `Activation` con semántica de
"evento que dispara la verificación" (runtime monitoring) — para `Response` eso es
el evento anterior (coincide con lo que pm4py espera), pero para `Precedence` es el
evento **posterior** (el que, al ocurrir, dispara "¿ya pasó el prerrequisito?").
pm4py en cambio siempre espera `act_couple[0]=prerequisito`. Fix: `_PRECEDENCE_LINEAGE`
en `evaluacion/metrics.py` invierte `(target, activation)` solo para esa familia de 6
plantillas. **Esto invalida por completo el intento de fix del `#10.3` de ayer**
(que asumía, incorrectamente, que ninguna plantilla necesitaba inversión).

**Causa raíz (`init`)**: celdas `Activation` vacías (plantillas unarias) llegan como
`NaN` de pandas; `str(nan) == 'nan'` (string no vacío) rompía la detección de
"unaria". Fix: `_clean_activity` ahora chequea `pd.isna(raw)` primero.

**Confirmado por el usuario tras el fix**: self-check de CONF = **100%** sobre
`test_split.csv`. El cálculo de CONF ahora es correcto y confiable.

### 13.2 RED revertido a la definición temporal (Graziosi et al. 2024)

Al pedirle al usuario que describiera la metodología de las 4 métricas para
verificarla contra el código, se detectó que la definición de RED activa desde el
merge de §11 (posición **ordinal**, `indice/longitud * 100`) no coincide con la
definición del paper de referencia ni con la que el usuario tenía documentada
(posición **temporal**, `(timestamp-inicio)/(fin-inicio)`). Revertido en
`evaluacion/metrics.py::compute_red` a la definición temporal original (escala
`[0,1]`, con la guarda para trazas de instante único). CTD, 2GD y CONF sí coincidían
exactamente con la descripción del usuario — solo RED estaba mal.

### 13.3 Estado actual y siguiente paso

Con ambos fixes (CONF y RED) ya en `origin/gan-module` (commits `47c29d6`,
`36bc33e`), **ningún número de CONF ni de RED reportado hasta ahora en este archivo
es comparable con lo que se obtendría hoy** — todos se calcularon con al menos uno
de los dos bugs presentes. Antes de reportar cualquier conclusión sobre el
desempeño de `GANTrainerV2`, hay que volver a correr la evaluación completa:

```
python dg_training.py -m transformer_wgan
python dg_prediction.py
```

Y comparar las 4 métricas resultantes (ya todas con cálculo correcto) contra la
tabla de referencia de §5 — recordando que el origen exacto de esa tabla de
referencia sigue con la duda abierta de §11.5 (¿bajo qué versión de RED se obtuvo
el 0,0202?). Dado que la definición ya quedó fijada a la temporal (la única
consistente con el paper), esa comparación ahora sí es metodológicamente válida.

---

## 14. Resultado de validación final — primera comparación sin bugs conocidos (2026-08-03)

Corrida real: `python dg_training.py -m transformer_wgan` + `python dg_prediction.py`
sobre `RunningExample`, 10 réplicas, con los fixes de CONF (§13.1) y RED (§13.2) ya
aplicados.

| Métrica | Referencia V4 (§5) | Corrida real (media, 10 réplicas) | std | Relación |
|---|---|---|---|---|
| RED | 0,0202 | 0,0491 | 0,0071 | ~2,4x más alto |
| CTD | 2.093 s (0,58 h) | 4.009 s (1,11 h) | 120 s (0,033 h) | ~1,9x más alto |
| 2GD | 0,1273 | 0,1302 | 0,0062 | Prácticamente igual (+2,3%) |
| CONF | 87,90% | 88,62% | 1,35 pp | Prácticamente igual, levemente mejor |

**Verificación del marco de interpretación del usuario — correcto en las 4 métricas**:
RED y 2GD son adimensionales en `[0,1]`, cercano a 0 es mejor (EMD/TVD entre
distribuciones ya normalizadas). CTD tiene unidades de tiempo (segundos/horas),
cercano a 0 es mejor. CONF está en `[0,1]` (o %), cercano a 100% es mejor. Esto
coincide con los docstrings de `evaluacion/metrics.py` y con la metodología de
Graziosi et al. (2024).

**Interpretación**: esta es la primera comparación de toda la sesión que es
genuinamente válida de punta a punta — mismo dataset, misma arquitectura
(`GANTrainerV2`), sin ninguno de los bugs de CONF o RED que se fueron encontrando y
corrigiendo. 2GD y CONF prácticamente igualan (CONF incluso supera levemente) la
referencia histórica. RED y CTD están ~2x por encima — un factor razonable de
variabilidad entre corridas de un WGAN-GP (conocido por su varianza run-to-run), no
un indicio de degradación; ambas métricas miden fidelidad temporal fina, la
dimensión más difícil de aprender comparada con la estructura discreta de secuencia
(que 2GD sí captura casi perfecto).

**Nota importante sobre la "referencia"**: el número histórico (0,0202/2093s/87,90%)
nunca se pudo confirmar con un artefacto guardado (§11.5), y sabemos que su CONF
probablemente se calculó con el bug de `Activation`/`Target` que se corrigió hoy
(§13.1). No debe tratarse como una meta absoluta a igualar — es una referencia
aproximada. **El resultado de esta sección (§14) es, con todo lo verificado hasta
ahora, el número más confiable que existe sobre el desempeño real de V4/`GANTrainerV2`.**

### 14.1 Pendientes que siguen abiertos (sin cambios respecto a §11.5/§8)

Métrica de novedad/diversidad, submódulo `GenerativeLSTM` sin commitear.
~~Verificación del origen del RED=0,0202 de referencia~~ — **resuelto en §15**: no
hacía falta encontrar el artefacto original, la explicación estadística alcanza.

---

## 15. Estudio de varianza ENTRE entrenamientos — la brecha de §14 no era real (2026-08-04)

### 15.1 Motivación

§14 dejó una duda abierta: RED (0,0491) y CTD (1,11h) salieron ~2x por encima de la
referencia histórica de V4, mientras 2GD y CONF prácticamente la igualaban. Esa
comparación usaba **un solo modelo entrenado una vez**, evaluado con 10 réplicas de
generación — es decir, medía varianza de *muestreo de generación*, no varianza de
*entrenamiento* (qué tan distinto sale un modelo con otra semilla). Se construyó
`estudio_varianza_transformer_wgan.py` para correr **10 entrenamientos completos e
independientes** (cada uno invocando `dg_training.py`/`dg_prediction.py` como
subproceso separado, sin compartir estado de TensorFlow entre corridas), y comparar
la media de cada corrida entre sí.

### 15.2 Resultado — la referencia histórica es el mejor caso, no el caso típico

| Métrica | Referencia V4 (§5) | Rango observado (10 entrenamientos independientes) | Media | std |
|---|---|---|---|---|
| RED | 0,0202 | [0,0221 – 0,1142] | 0,0552 | 0,0267 |
| CTD_horas | 0,58 h | [0,598 h – 1,189 h] | 0,752 h | 0,182 h |
| 2GD | 0,1273 | [0,1256 – 0,1457] | 0,1349 | 0,0074 |
| CONF | 87,90% | [88,19% – 90,44%] | 89,21% | 0,74 pp |

**La referencia de RED y CTD cae en el borde inferior (el mejor caso) del rango
observado, no en el centro.** Retroactivamente tiene sentido: el comentario en
`dg_training.py` que documentaba esos valores decía literalmente
`# Configuracion v4 CPU — mejor iteracion` — "mejor", no "típica". Nunca fue un
promedio representativo; era el resultado más favorable de una serie de intentos.
Comparar una corrida promedio contra el mejor caso histórico de otra serie de
corridas iba a verse "peor" sin que hubiera ninguna regresión real — es estadística
básica (media vs. máximo), no un problema del modelo.

**CONF además supera consistentemente la referencia**: las 10 corridas dieron entre
88,19% y 90,44% — el *mínimo* de las 10 corridas ya le gana al histórico 87,90%.

### 15.3 Hallazgo genuino: RED y CTD son mucho más inestables entre entrenamientos que 2GD/CONF

Coeficiente de variación (std/media) entre las 10 corridas de entrenamiento:

| Métrica | CV (std/media) |
|---|---|
| RED | 48% |
| CTD | 24% |
| 2GD | 5,5% |
| CONF | 0,8% |

El generador aprende la estructura de secuencia (2GD) y la conformidad de reglas
(CONF) de forma muy estable corrida tras corrida. La fidelidad temporal fina (RED,
CTD) varía mucho más según la semilla de entrenamiento — es la parte más volátil
del modelo. Esto es consistente con la arquitectura: los canales categóricos
(softmax de actividad/rol) tienen una señal de entrenamiento más directa que los
canales continuos de tiempo (sigmoid de `dur`/`wait`), que dependen de la calidad
del gradient penalty y son más sensibles a la inicialización.

### 15.4 Conclusión

**No hace falta tunear nada para "corregir" una degradación — no la hay.** El
modelo V4/`GANTrainerV2`, con la configuración actual, produce resultados dentro
(o mejores, en el caso de CONF) del rango que generó la referencia histórica. Si se
quisiera perseguir algo a futuro, sería un objetivo distinto y opcional: **reducir
la varianza** de RED/CTD entre corridas de entrenamiento (más estabilidad, no
necesariamente mejor promedio) — posibles palancas sin explorar: learning rate
schedules, más epochs, promediado de pesos (EMA), o ajustar el peso del gradient
penalty. Ninguna de estas se ha probado ni es urgente.

Archivo de resultados: `estudio_varianza_transformer_wgan_20260804_110034.csv`
(raíz del repo, 10 corridas).

---

## 16. Borrador real del Paper 2 recibido y cruzado contra la implementación (2026-08-06)

El usuario compartió el PDF del borrador: *"Rule-Guided Generative Adversarial Networks
for Enhanced What-if Process Simulation"* — framework llamado **RULE-GAN**
(Rule-driven Unseen Log Enhancement GAN). No es un archivo del repo (se compartió como
adjunto en la conversación), pero queda documentado aquí porque define el marco de
referencia para todo el trabajo de código de esta rama.

### 16.1 Estructura del borrador

Secciones 1 (Introduction), 2 (Background) y 3 (Related Work) están escritas completas,
con tabla comparativa (Table 1) contra Fast Synthetic, ProcessGAN, PURPLE, Dynamics[4]
y CVAE[8]. **Secciones 4 (Proposed Approach), 5 (Implementation), 6 (Experimental
Evaluation) y 7 (Conclusions) están vacías — solo el título.** Todo el trabajo de
`GANTrainerV2`, los fixes de métricas, y los resultados de §14-15 es exactamente lo que
falta redactar ahí. También hay un placeholder sin terminar en la Introducción:
*"Experimental results demonstrated that....."*

### 16.2 Confirmación cruzada — el fix de RED (§13.2) era correcto

La Sección 2 del paper define RED textualmente como *"measures temporal realism by
analyzing **when events occur within a trace**"* — la definición **temporal**, no
ordinal. Confirma, con el propio texto del paper, que la redefinición ordinal que se
había colado en el código (§11.2) nunca debió estar ahí, y que revertirla a la
definición temporal (§13.2) fue la decisión correcta. CTD, 2GD y CONF también están
descritas en el paper exactamente como quedaron implementadas — el trabajo de esta
rama está alineado con lo que el paper necesita reportar.

### 16.3 ⚠️ Anonimato roto — mismo problema que Paper 1 (`CLAUDE.md` §7)

La referencia **[4]** del Paper 2 dice literalmente: *"BlindAuthors: Blind paper. PeerJ
Computer Science 10, e2094 (May 2024)"* — **idéntico al problema ya documentado en el
`CLAUDE.md` del Paper 1**: volumen, artículo y fecha identifican inequívocamente el
framework "Dynamics" en una revisión doble-ciego. Bloqueante si el venue es doble-ciego
— debe corregirse antes de someter, en ambos papers.

### 16.4 Detalles menores detectados

- Error de idioma en Related Work: *"these approaches [10],[3] **y** [5] share a common
  limitation"* — una "y" en español se coló en el texto en inglés.
- La Etapa 2 del framework (Adversarial Training) se describe como *"generator and
  discriminator focused on structural patterns"* — pero el discriminador real
  (`model_wgan_transformer.py`) también incorpora Time2Vec para codificar tiempo
  (`dur`/`wait`), no solo estructura categórica. Precisar al redactar Secciones 4/5.

### 16.5 Estado

Solo análisis — sin cambios de código. Pendiente de que el usuario indique qué hacer a
continuación (probablemente redactar las Secciones 4-7 con base en el trabajo ya
validado de §10-15).

---

## 17. Comparación contra el protocolo de evaluación de CVAE (Graziosi et al. 2024) — la fuente primaria de nuestras métricas (2026-08-06)

El usuario compartió el PDF completo del paper de CVAE (arXiv:2411.02131) — la fuente
que `evaluacion/metrics.py` ya citaba para RED/CTD/2GD/CONF, pero que hasta ahora solo
conocíamos indirectamente. Se comparó su protocolo experimental (Sección V del paper)
contra lo que tenemos implementado y validado.

### 17.1 Dónde coincidimos exactamente (confirmado, sin cambios necesarios)

| Elemento del protocolo CVAE | Nuestro pipeline |
|---|---|
| Split cronológico 70%-10%-20% | `GANTrainerV2._split_timeline_70_10_20` |
| 10 logs generados por modelo, cada uno del tamaño del test set | `_run_gan_pipeline`, `n_runs=10`, `num_cases=n_test_cases` |
| RED = EMD de posición temporal **dentro de la traza** (nota al pie 7 del paper: explícitamente distinta de AED, que mide el horizonte del log completo) | `compute_red` (revertida en §13.2) — coincide exactamente, incluida la distinción RED-vs-AED que motivó la corrección |
| CTD = EMD de tiempos de ciclo | `compute_ctd` |
| 2GD = EMD de bigramas (directly-follows) | `compute_2gd` |
| CONF = % de restricciones DECLARE satisfechas, soporte≥90% | `compute_conf` (base) |
| Baseline "optimista" `train_log` graficado junto a los modelos generativos (Fig. 2) | `dg_boxplot.py` — ya existía sin comitear (recuperado en §11), diseñado explícitamente para replicar ese panel |
| Convención de mejor/peor por métrica | Idéntica en nuestros docstrings |

### 17.2 Tres gaps concretos — piezas del protocolo que el paper usa y nosotros no

**1. Análisis de variantes (Tabla III del paper) — la pieza que falta para sostener "enhancing changes".**
Protocolo exacto: para cada uno de los 10 logs generados, contar (a) variantes totales
distintas, (b) cuántas ya existían en el log de entrenamiento, (c) cuántas ya existían
en el log de test; promediar entre las 10 corridas. La diferencia (a)−(b) es el número
de variantes genuinamente nuevas — el dato que sostendría la afirmación central de
RULE-GAN. Es exactamente la "métrica de novedad/diversidad" pendiente desde §7/§8,
ahora con especificación operacional exacta en vez de solo la idea.

**2. CONF filtrado a variantes novedosas (nota al pie 8 del paper).**
Cita textual: *"To ensure fairness, only generated variants that do not already appear
in the training log are used for this analysis."* El CONF de la Fig. 2 del paper NO se
calcula sobre todas las trazas generadas — solo sobre las genuinamente nuevas. Responde
"¿el comportamiento *nuevo* que inventa el modelo sigue siendo conforme?", que es
justo la pregunta de RULE-GAN. Nuestro `compute_conf` actual evalúa sobre todas las
trazas sin este filtro — deberíamos calcular ambos (general y solo-novedosas).

**3. El baseline `train_log` real (Sección V-D del paper) es distinto de nuestro
self-check de §13.1.**
El self-check de §13.1 comparó `test_split.csv` **contra sí mismo** — fue una
herramienta de depuración (¿funciona el cálculo de CONF?), no el baseline del paper.
El `train_log` real de CVAE: dividir train+val en **4 partes cronológicas no
solapadas**, cada una del tamaño del test set, comparar cada una contra el test set —
una distribución de referencia con datos reales distintos al test, no una comparación
trivial idéntica. Todavía no construido para el reporte final.

### 17.3 Dato que ya existe pero no se está capturando — análogo a RQ3/Tabla IV

CVAE mide (Tabla IV) qué tan bien el modelo reproduce la proporción condicional
objetivo. Nuestro mecanismo es distinto (rejection sampling contra `train_prop` en vez
de una variable de condicionamiento explícita), pero la pregunta es análoga: ¿qué tan
bien logra el GAN reproducir la proporción objetivo de trazas que cumplen la regla
DECLARE? El dato **ya se calcula** en `GANPredictor._generate_traces`
(`achieved = n_cond/max(n_accepted,1)`, impreso en consola) pero no se captura ni se
tabula — ganancia barata, el cálculo ya existe.

### 17.4 Gap de alcance (más grande, pendiente de decidir)

CVAE compara contra `lstm1`/`lstm2` (el LSTM original de Camargo et al. — mismo
linaje que "Dynamics"/GENESIS). Para que RULE-GAN sostenga "GAN > LSTM en diversidad"
necesitaríamos correr el mismo protocolo (10 réplicas, mismas métricas) contra
`EventLogPredictor` (`GenerativeLSTM/`) sobre el mismo log — no hecho todavía; todo lo
validado en §10-15 fue GAN en aislamiento, nunca comparado cabeza a cabeza contra LSTM
bajo el mismo protocolo. Además CVAE valida en 4 configuraciones reales sustanciales
(782 a 129.615 trazas); nosotros validamos sobre todo en `RunningExample` (540 trazas
sintéticas) — diferencia de escala a tener presente para la Sección 6.

### 17.5 Estado

Solo análisis — sin cambios de código todavía. Pendiente de que el usuario priorice
cuál de estos gaps abordar primero (candidatos naturales por costo/impacto: 17.3
primero por ser gratis, luego 17.2.1 el análisis de variantes por ser el más crítico
para la afirmación central del paper).

---

## 18. Revisión de narrativa del Abstract/Introduction/Related Work (2026-08-06)

Antes de abordar los pendientes técnicos de §17, el usuario pidió revisar si el paper
tiene un objetivo y motivación claros — mismo tipo de auditoría que se hizo para la
introducción del Paper 1 (`CLAUDE.md` §17-18 de ese archivo).

### 18.1 Hallazgos de la revisión narrativa

- **Abstract**: motivación clara en general, pero 2 imprecisiones reales:
  1. Decía que los modelos LSTM *"lack a formal mechanism to incorporate exogenous
     business rules"* — falso para Dynamics[4], que sí tiene ese mecanismo (lo dice el
     propio Related Work del paper). Lo que le falta no es el mecanismo, es diversidad
     en cómo lo usa (rigidez autoregresiva).
  2. Decía *"benchmarked against LSTM-based generators"* — pero CVAE[8], el segundo
     baseline, no es un generador LSTM rígido: ya resuelve diversidad vía muestreo del
     espacio latente (lo reconoce el propio Related Work: *"the CVAE promotes greater
     behavioral diversity"*). Agrupar ambos baselines bajo "LSTM-based" invita la
     pregunta obvia de un revisor: *"¿por qué no usar CVAE con condicionamiento
     declarativo?"*
- **Introducción**: fluye mejor que la del Paper 1 (cadena lógica más coherente). Un
  puente lógico flojo (concept drift → necesidad de what-if, son fenómenos endógeno vs.
  exógeno respectivamente) y un error de concordancia (*"This approaches"* →
  *"These approaches"*). Hallazgo importante: el párrafo 5 promete textualmente que la
  Etapa 4 del framework evalúa *"fidelity, diversity, and constraint satisfaction"* —
  **el propio paper ya se compromete a una evaluación de diversidad**, reforzando que
  §17.2 (análisis de variantes) no es opcional.
- **Related Work**: el párrafo del trade-off Dynamics-vs-CVAE (expresivo-pero-rígido
  vs. diverso-pero-sin-expresividad-formal) es la mejor frase de todo el borrador —
  articula con precisión el hueco que RULE-GAN llena. Se detectó además un probable
  **error factual en la Tabla 1**: la fila de CVAE marca ✓ en "PMS as-is"/"PMS to-be"
  (Process Model Simulation), pero tras leer el paper de CVAE completo (Secciones IV y
  V), **CVAE nunca descubre ni simula un modelo de proceso — genera y evalúa el log
  directamente contra el log de test, sin pasar por Simod ni por ningún motor de
  simulación**. Esa fila de la Tabla 1 necesita corregirse.

### 18.2 Respuesta a la pregunta pendiente de §17: ¿el log generado es resultado de una simulación?

**En CVAE: no. Es la salida directa del decoder**, evaluada contra el log de test sin
ningún paso de descubrimiento/simulación de proceso. Esto tiene una implicación
práctica importante: **nuestro pipeline GAN actual (`_run_gan_pipeline`) ya está en el
formato correcto para compararse contra CVAE sin cambios** (genera y evalúa el log
directo, igual que ellos). Pero para comparar contra Dynamics/LSTM bajo su propia
definición de "what-if simulation" (que sí incluye Simod → PSM TO-BE → simulación
real), sigue haciendo falta el paso que se identificó como faltante en la sesión
anterior (conectar Simod al camino GAN). Confirma que los dos benchmarks (§17.4)
requieren diseños experimentales genuinamente distintos, no el mismo protocolo con el
modelo cambiado.

### 18.3 Terminología: "restrictive/enhancing changes" descartada, se usa "counterfactual" en su lugar

Antes de anclar el par "restrictive changes"/"enhancing changes" en el abstract, se
verificó contra la literatura (búsqueda web). Resultado: **"restrictive" ya tiene un
significado establecido y distinto en el vecindario técnico exacto de este paper**
(subsumption de restricciones DECLARE/MINERful: una restricción es "más restrictiva"
cuando acota más el espacio de comportamiento válido — p.ej. `ChainSuccession` es más
restrictiva que `Succession` — nada que ver con si el comportamiento generado es nuevo
o ya visto). Usar "restrictive changes" con nuestro sentido (solo reproduce lo ya
visto) habría chocado con ese significado establecido, en un paper que usa MINERful
extensamente — mismo tipo de sobrecarga terminológica ya señalada como problema
recurrente en el `CLAUDE.md` del Paper 1.

En su lugar se adoptó vocabulario ya anclado en el propio paper y en su cadena de
citas: **"counterfactual"** (ya usado en el párrafo 1 de la Introducción original:
*"counterfactual logical changes not present in the historical data"*, y con respaldo
bibliográfico directo vía Buliga et al., citado por CVAE como [29],
*"Counterfactuals and ways to build them"*) para el comportamiento nuevo-pero-válido, y
**"replicative, in-distribution"** para el comportamiento que solo recombina patrones
ya vistos.

### 18.4 Abstract corregido (acordado, listo para pegar en el `.tex`)

```latex
\begin{abstract}
What-if process simulation is essential to evaluate the impact of hypothetical changes for process improvement. However, current LSTM-based architectures suffer from structural rigidity due to their autoregressive nature, generating low-diversity synthetic logs that over-represent frequent patterns. Even when a formal mechanism to incorporate exogenous business rules is available, as in declarative-constraint-guided approaches, this same autoregressive rigidity confines the generated behavior to replicative, in-distribution variations of already-observed patterns, rather than enabling genuinely novel, counterfactual process behaviors that comply with the imposed rules without being present in the historical data.
%
This paper proposes a rule-guided deep learning architecture that synergizes Generative Adversarial Networks (GANs) with DECLARE declarative constraints. The GAN component fosters structural diversity by decoupling sequence generation from fixed patterns. Simultaneously, DECLARE logic serves as a formal conceptual model that constrains the generative space, ensuring that synthetic traces adhere to predefined business invariants and logical dependencies.
%
The proposed framework is benchmarked against two complementary families of state-of-the-art generators: declarative-constraint-guided LSTM architectures, representative of expressive yet structurally rigid approaches, and latent-variable models such as conditional variational autoencoders, representative of diverse yet formally unconstrained approaches. Evaluation follows a multidimensional suite: conformance scores for logical consistency, 2-Gram Distance (2GD) for structural fidelity, and Relative Event Distribution (RED) with Cycle Time Distribution for temporal realism. Preliminary results on synthetic and real-world event logs demonstrate that our approach significantly outperforms both baseline families in generating novel, non-repetitive, yet strictly compliant process behaviors. This hybrid approach bridges the gap between stochastic data-driven generation and formal conceptual modeling, enabling more robust and expressive what-if analysis.
\end{abstract}
```

### 18.5 Estado

Abstract corregido y acordado. Pendiente: aplicar el mismo vocabulario
(counterfactual / replicative-in-distribution) de forma consistente cuando se revisen
Introduction y Related Work a fondo, y luego retomar los pendientes técnicos de §17.

---

## 19. Auditoría del Background (Sección 2) y de la Tabla 1 — hallazgo clave sobre ProcessGAN (2026-08-06)

El usuario reenvió el mismo borrador (confirmado idéntico, sin las correcciones de §18
aplicadas todavía) pidiendo una nueva pasada. Se auditó el Background (no revisado a
fondo antes) y se revisó la Tabla 1 con más cuidado.

### 19.1 Background — hallazgos

- **Misma inconsistencia predictive/prescriptive que el Paper 1** (`CLAUDE.md` §7): el
  texto dice *"unseen traces primarily supports **prescriptive** goals"*, pero la Tabla
  1 clasifica a Rule-GAN/Dynamics/CVAE como *"Predictive / simulation"*. Aparece en
  ambos papers de este grupo de investigación — vale la pena resolverlo con el mismo
  criterio en los dos.
- Falta definir **"counterfactual"** explícitamente en el Background — es central desde
  el Abstract pero nunca se define formalmente.
- Cita [11] (*International Journal of Religion*) para la distinción as-is/to-be:
  verificada como real y correcta (no es un error de referencia), pero es un venue de
  bajo perfil para una afirmación fundacional que la referencia [7] (Dumas et al.,
  ya citada en el mismo párrafo) cubre de forma más autorizada.
- Cita genérica [14] compartida para las afirmaciones de LSTM y de GAN — una fuente más
  específica para GANs en process mining (p.ej. Taymouri et al., ya citado por CVAE)
  sería más fuerte.
- Menores: *"allow to validate"* → *"allow validating"* (calco del español);
  *"real logs.[14]"* (cita debería ir antes del punto).

### 19.2 Tabla 1 — hallazgo importante: ProcessGAN tensiona el argumento arquitectónico central

**ProcessGAN[10] — también una GAN — aparece con Trace Diversity = ✗ en la Tabla 1.**
Esto contradice, en apariencia, la premisa del abstract de que *"The GAN component
fosters structural diversity by decoupling sequence generation from fixed patterns"* —
si fuera cierto solo por ser GAN, ProcessGAN también tendría diversidad alta.

La explicación está en el propio texto pero no se conecta explícitamente: ProcessGAN
está diseñado para **preservación de privacidad**, replicando la distribución real
(su objetivo de entrenamiento es *parecerse* al log, no explorar más allá de él). Es
decir: **la diversidad no viene gratis por la arquitectura GAN — depende del objetivo
de entrenamiento.** Sin explicar esto, un revisor va a preguntar exactamente por qué
RULE-GAN sí logra diversidad si ProcessGAN no. Se retoma este hallazgo en §20 como
evidencia de apoyo para el problema #2 del enfoque propuesto.

---

## 20. Redefinición del alcance del paper y propuesta de enfoque (2026-08-06)

### 20.1 Contexto — la pregunta que motivó esto

El usuario pidió repensar, a partir de todo lo visto de los trabajos relacionados, si
la propuesta del paper está bien cimentada antes de invertir más esfuerzo ("si no,
voy a sufrir después"). Se construyó un análisis de 3 ejes independientes para
ubicar el hueco real en la literatura:

| Eje | Dynamics[4] | CVAE[8] | ProcessGAN[10] | Fast Synthetic[3]/PURPLE[5] |
|---|---|---|---|---|
| Expresividad formal (DECLARE) | ✓ | ✗ (binario) | ✗ | ✗ (manual) |
| Diversidad/novedad genuina | ✗ (LSTM rígido) | ✓ (confirmado, Tabla III de su paper) | ✗ (por diseño, ver §19.2) | ✗ |
| Simulación what-if completa (Simod → PSM TO-BE → simulación) | ✓ | ✗ (confirmado leyendo su paper completo) | ✗ | Parcial (PURPLE, modelo manual) |

**Ningún trabajo ocupa las 3 celdas a la vez** — hueco real, no retórico.

**Pero, honestamente, tampoco nosotros lo ocupamos todavía**: de los 3 ejes, solo el de
expresividad formal está sólidamente validado (`CLOUD.md` §10-15). La diversidad
genuina no tiene evidencia empírica (es exactamente el análisis de variantes pendiente
de §17.2.1). La simulación completa no está conectada para el camino GAN (confirmado
dos veces: en la discusión del framework base y al leer el paper de CVAE completo,
§18.2) — metodológicamente hoy estamos al nivel de CVAE (evaluación a nivel de log),
no al de Dynamics (simulación completa), pese a que el título promete
*"What-if Process **Simulation**"*.

### 20.2 Decisión de alcance (acordada)

**Se deja la integración con simulación completa (Simod → PSM TO-BE → simulación,
eje 3) explícitamente como *future work*.** El paper no se somete afirmando resolver
los 3 ejes — se posiciona sobre los 2 que sí se pueden defender con evidencia:
expresividad formal + diversidad genuina, evaluadas a nivel de log (mismo protocolo
que usa CVAE). Precedente directo: CVAE hace exactamente este tipo de acotación en su
propia conclusión (*"In the future, we plan to extend the log generation by also
taking into account resources..."*).

### 20.3 Propuesta de enfoque con el alcance acotado

RULE-GAN se reposiciona como una mejora del **motor de generación de trazas** dentro
del pipeline what-if más amplio (el de Dynamics/GENESIS) — no como un framework de
simulación end-to-end nuevo. La afirmación central pasa a ser: *dado un log real y una
política DECLARE, generar un log sintético que sea simultáneamente conforme a esa
política y genuinamente diverso respecto al histórico* — algo que ningún generador
existente logra a la vez. Ese log queda listo para conectarse al resto del pipeline
(Simod → PSM TO-BE → simulación) en trabajo futuro.

### 20.4 Problemas que soluciona (cada uno anclado a un competidor específico)

1. **El problema de CVAE — diversidad sin expresividad formal.** CVAE logra diversidad
   genuina vía muestreo del espacio latente, pero solo puede condicionar con una
   variable binaria, no con una política de negocio explícita y verificable. RULE-GAN
   reemplaza ese condicionamiento binario por restricciones DECLARE formales.
2. **El problema de Dynamics — expresividad sin diversidad.** Dynamics puede imponer
   una política DECLARE explícita, pero su generador LSTM autoregresivo solo filtra
   continuaciones ya aprendidas del histórico — nunca inventa una secuencia
   genuinamente nueva que también cumpla la regla. RULE-GAN, al generar la traza
   completa desde ruido (no paso a paso desde un prefijo real), no tiene esa
   limitación estructural — **pendiente de prueba empírica (§17.2.1), no se puede
   afirmar solo por diseño.**
3. **Problema metodológico secundario, ya resuelto en gran parte.** CVAE construyó un
   protocolo de evaluación riguroso (RED/CTD/2GD/CONF + análisis de variantes + ratio
   condicional) pero solo para condicionamiento binario. Nadie lo ha aplicado a un
   generador condicionado por reglas DECLARE — ya se construyó y depuró esa base en
   `CLOUD.md` §10-15 (contribución metodológica exportable, no solo un medio para
   validar RULE-GAN).

### 20.5 Consecuencia directa sobre las prioridades técnicas

Con este alcance, el análisis de variantes (§17.2.1) deja de ser "importante" y pasa a
ser **innegociable** — es la única evidencia posible del problema #2, que es ahora
literalmente la afirmación central del paper. Es el siguiente paso técnico obligatorio.

### 20.6 Efecto colateral anotado, sin resolver todavía

El título (*"Enhanced What-if **Process Simulation**"*) y parte del abstract corregido
en §18.4 siguen prometiendo simulación completa. Con el alcance acotado, hay que
revisar en algún momento si el título necesita suavizarse o si se mantiene aclarando
explícitamente que la integración con el motor de simulación queda como *future work*.
Pendiente para cuando se retome el abstract (el usuario pidió dejarlo para el final).

---

## 21. CORRECCIÓN de §20 — la simulación completa NO queda como future work; se reutiliza código ya existente (2026-08-06)

**Esta sección corrige la decisión de alcance de §20.2.** El usuario compartió la
Figura 2 del paper de Dynamics[4] (pipeline completo: Inputs → Simulation Model
Discovery → Constrained-Sequences Generation → Merge and Simulation of BPS Models,
con 5 módulos numerados ①-⑤) y propuso: **tocar solo el módulo ③** (el
Hallucinator — LSTM en Dynamics, GAN en RULE-GAN), reutilizando ①②④⑤ sin cambios.

### 21.1 Verificación técnica (confirmado leyendo `dg_prediction.py`)

La rama LSTM de `main()` ya ejecuta exactamente la secuencia de la Figura 2:
```
① reglas (rules.ini, ya disponible para ambos caminos)
③ call_predict(...)                         ← LSTM Hallucinator
② generate_bps_model(r["input"], ...)        ← Simod descubre ASIS BPS Model
④ generate_bps_model(r["hallucinated"], ...) ← Simod descubre el modelo TO-BE
⑤ adapt_resources(...) + simulate_model(...) + simulate_bimp(...)  ← merge + Simulate
```
`generate_bps_model`, `adapt_resources`, `simulate_model`, `simulate_bimp`
(`dg_prediction.py` líneas 84, 91, 100, 222) son funciones de módulo independientes,
agnósticas al método de generación — solo reciben rutas de carpetas, no les importa
si el log adentro lo produjo un LSTM o una GAN. `_run_gan_pipeline` (línea 321) hoy
genera con la GAN (③) y **retorna temprano** (líneas 418-420) sin llamar a nada de
esto — no porque falte construir algo nuevo, sino porque nadie conectó la llamada
todavía.

**Conclusión: NO es trabajo de investigación en simulación pendiente — es reutilizar
código ya validado** (el mismo que ya usa el benchmark LSTM). La estimación de §20 de
tratar esto como *future work* completo era demasiado conservadora; se retira esa
recomendación.

### 21.2 Diseño de los dos benchmarks (reemplaza el alcance acotado de §20.2-20.3)

- **Contra Dynamics/LSTM**: comparación a **nivel de pipeline completo**. Mismos
  módulos ①②④⑤; se intercambia solo ③ (LSTM vs. GAN); se comparan las métricas de
  desempeño de la simulación what-if final (no solo del log generado). Responde:
  *"¿mejora el resultado de simulación al cambiar el generador, con todo lo demás
  igual?"*
- **Contra CVAE**: comparación a **nivel de módulo generador únicamente** — CVAE no
  tiene ①②④⑤ (confirmado en §18.2: nunca simula, solo genera y evalúa el log
  directamente), así que ahí la comparación justa es log-contra-log con su propio
  protocolo (RED/CTD/2GD/CONF/variantes), sin simulación de por medio.

Dos escenarios justos y distintos, cada uno igualando el nivel de comparación al que
opera cada baseline — no el mismo protocolo con el modelo cambiado.

### 21.3 La expresividad no se reclama como contribución propia

El mecanismo DECLARE (módulo ①, `rules.ini`/`evaluate_condition`) se hereda de
Dynamics — no es una contribución de RULE-GAN. La contribución real y distintiva es
una sola, concentrada en el módulo ③: **diversidad genuina sin perder la
expresividad heredada**. Esto reemplaza el listado de "3 problemas" de §20.4 por un
solo problema central, probado en dos niveles distintos (pipeline completo vs.
Dynamics, módulo generador vs. CVAE) — mensaje más nítido que el de §20.

### 21.4 Estado

Decisión de alcance final (reemplaza §20.2-20.4). Sigue pendiente conectar
`_run_gan_pipeline` con los módulos ②④⑤ para completar el benchmark contra Dynamics —
tarea de ingeniería modesta dado lo verificado en §21.1, no un proyecto de
investigación aparte. El análisis de variantes (§17.2.1) sigue siendo el paso más
urgente (necesario para ambos benchmarks). Pendiente también: enlazar esta propuesta
con una problemática concreta de process mining — ver discusión en curso.

---

## 22. Motivación práctica y precisión crítica: secuencias nuevas, no actividades nuevas (2026-08-06)

### 22.1 Motivación práctica (contexto de process mining)

Se articuló el "para qué le importa esto a un analista de negocio", análogo al
framing del recomendador en el Paper 1. Resumen: cuando la política a evaluar tiene
poco o ningún precedente histórico, un generador rígido (LSTM) solo puede repetir
casi-copias de los pocos casos que ya la cumplían por casualidad — dándole al
analista un rango de resultados de simulación artificialmente angosto y
sobreconfiado, precisamente en el escenario donde más importa tomar una buena
decisión (una política sin precedente claro). RULE-GAN no promete "trazas más
interesantes" — promete una base de decisión más honesta.

**Conexión opcional con el Paper 1** (no obligatoria, se puede mencionar como
contexto): GENESIS responde "¿qué política probar?"; RULE-GAN responde "¿qué tan
confiable es la simulación de esa política, sobre todo si es nueva?" — problemas
complementarios en el mismo pipeline, sin dependencia técnica entre ambos.

### 22.2 CORRECCIÓN CRÍTICA — no son actividades nuevas, son secuencias/órdenes nuevos de actividades ya existentes

Al discutir la motivación, se detectó un riesgo real de sobre-promesa: la idea de que
el analista podría especificar **actividades** que no existen en el log histórico.
**Esto es falso y hay que evitarlo explícitamente en el paper.**

Verificado en código: el generador termina en
`TimeDistributed(Dense(n_activities, softmax))`, donde `n_activities` se construye
a partir del vocabulario único de actividades del log de entrenamiento
(`GANTrainerV2._build_indexes`). Es matemáticamente imposible que ese softmax asigne
probabilidad a una actividad fuera de ese vocabulario — no existe esa salida. **El
LSTM de Dynamics tiene la misma restricción** (capa de salida softmax sobre el mismo
vocabulario cerrado), y **CVAE lo confirma explícitamente en su propio paper**:
*"the model outputs a probability distribution for each possible value and the
argmax operator is used to select the most likely one"*. Ningún modelo generativo
entrenado de esta forma puede producir una actividad nunca vista — no es una
limitación nuestra, es estructural a los tres enfoques.

**Lo que sí difiere entre LSTM y GAN**: el *orden* o la *combinación* de actividades
que **ya existen** en el vocabulario, cuando esa secuencia específica casi no
ocurrió en el histórico. Ejemplo: "Verificación de Antecedentes (C) antes de Aprobar
el Pago (P)" — C y P ya son actividades conocidas; lo novedoso es la secuencia
C-antes-de-P aplicada de forma consistente, no las actividades en sí.

**Implicación para el paper**: cualquier lenguaje sobre "comportamiento nunca antes
visto" debe leerse y redactarse como **variantes/secuencias nuevas de actividades
conocidas**, nunca como "actividades nuevas". Esto es exactamente lo que mide el
análisis de variantes de §17.2.1 (cuenta secuencias distintas, no vocabulario) — ya
estaba correctamente alcanzado, esta sección solo lo deja explícito para evitar que
se cuele una sobre-promesa en la redacción.

### 22.3 Abstract actualizado (reemplaza la versión de §18.4)

Incorpora: el alcance de módulo ③ únicamente (§21), el diseño de dos benchmarks a
niveles distintos (§21.2), que la expresividad DECLARE se hereda y no se reclama como
contribución propia (§21.3), y la motivación práctica de §22.1 — sin caer en la
sobre-promesa de §22.2.

```latex
\begin{abstract}
What-if process simulation is essential to evaluate the impact of hypothetical changes for process improvement. However, current LSTM-based architectures suffer from structural rigidity due to their autoregressive nature, generating low-diversity synthetic logs that over-represent frequent patterns. Even when a formal mechanism to incorporate exogenous business rules is available, as in declarative-constraint-guided approaches, this same autoregressive rigidity confines the generated behavior to replicative, in-distribution variations of already-observed patterns, rather than enabling genuinely novel, counterfactual process behaviors that comply with the imposed rules without being present in the historical data. This limitation is most consequential precisely when it matters most: for policies with little or no historical precedent, a rigid generator can only replay near-identical instances of the few compliant cases observed, yielding an artificially narrow and overconfident simulation of the policy's true operational impact.
%
This paper proposes RULE-GAN, a rule-guided deep learning architecture that replaces the autoregressive generation core of declarative-constraint-guided what-if simulation pipelines with a Generative Adversarial Network (GAN), while preserving their established DECLARE-based constraint-checking mechanism unchanged. By generating each synthetic trace as a whole from a latent noise vector rather than by conditioning on real historical prefixes, the GAN component decouples sequence generation from fixed patterns, fostering structural diversity, while the inherited DECLARE logic continues to constrain the generative space so that synthetic traces adhere to the imposed business invariants.
%
The proposed approach is evaluated against two complementary state-of-the-art baselines, each assessed at the level at which it operates: a declarative-constraint-guided LSTM architecture, compared end-to-end through the full simulation pipeline on what-if performance metrics, and a conditional variational autoencoder, compared directly at the level of generated event logs using a multidimensional evaluation suite---conformance scores for logical consistency, 2-Gram Distance (2GD) for structural fidelity, and Relative Event Distribution (RED) with Cycle Time Distribution for temporal realism. Preliminary results on synthetic and real-world event logs demonstrate that our approach significantly outperforms both baselines in generating novel, non-repetitive, yet strictly compliant process behaviors. This hybrid approach bridges the gap between stochastic data-driven generation and formal conceptual modeling, enabling more robust and trustworthy what-if analysis.
\end{abstract}
```

### 22.4 Estado

Abstract actualizado, pendiente de confirmación del usuario. La aclaración de §22.2
(secuencias vs. actividades) debe propagarse también a Background/Introduction cuando
se revisen a fondo (ya tienen lenguaje de "unobserved"/"counterfactual" que debe
quedar consistente con esta precisión).

---

## 23. Iteración final del Abstract y de la Tabla 1 (2026-08-06)

### 23.1 Abstract — vuelta a la versión original con correcciones mínimas

Tras varias vueltas de reescritura más ambiciosa (§22.3, inspirada en la disciplina
estructural del abstract de CVAE), el usuario decidió que el abstract original ya
estaba bien y que solo hacían falta las 2 imprecisiones puntuales + una frase de gap
— sin adoptar el resto de cambios de tono/estructura de esa iteración. Versión final
acordada:

```latex
What-if process simulation is essential to evaluate the impact of hypothetical changes for process improvement. However, current LSTM-based architectures suffer from structural rigidity due to their autoregressive nature, generating low-diversity synthetic logs that over-represent frequent patterns. As a result, the behavior these models generate remains largely replicative, reproducing variations of already-observed patterns rather than genuinely novel, counterfactual process behaviors that are logically valid yet absent from the historical data. Existing approaches thus face a trade-off between these two properties: declarative-constraint-guided methods offer formal expressiveness but remain structurally rigid, while latent-variable models such as conditional variational autoencoders achieve greater diversity but lack a mechanism for imposing explicit business rules.
%
This paper proposes a rule-guided deep learning architecture that synergizes Generative Adversarial Networks (GANs) with DECLARE declarative constraints. The GAN component fosters structural diversity by decoupling sequence generation from fixed patterns. Simultaneously, DECLARE logic serves as a formal conceptual model that constrains the generative space, ensuring that synthetic traces adhere to predefined business invariants and logical dependencies.
%
The proposed framework is benchmarked against two complementary baselines representative of this trade-off---a declarative-constraint-guided LSTM generator and a diversity-oriented conditional variational autoencoder---using a multidimensional evaluation suite: conformance scores for logical consistency, 2-Gram Distance (2GD) for structural fidelity, and Relative Event Distribution (RED) with Cycle Time Distribution for temporal realism. Preliminary results on synthetic and real-world event logs demonstrate that our approach significantly outperforms baseline models in generating novel, non-repetitive, yet strictly compliant process behaviors. This hybrid approach bridges the gap between stochastic data-driven generation and formal conceptual modeling, enabling more robust and expressive what-if analysis.
```

Cambios respecto al original, solo 3, nada más:
1. La frase *"These models also lack a formal mechanism..."* (imprecisa, falsa para
   Dynamics) se reemplazó por una consecuencia directa de la rigidez, nombrando
   explícitamente **"replicative"** vs. **"counterfactual"** como el par conceptual
   central — sin el matiz de "aunque tenga mecanismo formal" (ese matiz ya vive en la
   frase de gap que sigue, no hacía falta repetirlo).
2. Frase de gap nueva, cierra el párrafo 1, nombra el trade-off real (expresivo-pero-
   rígido vs. diverso-pero-sin-expresividad) encontrado en el trabajo relacionado.
3. *"benchmarked against LSTM-based generators"* → nombra los dos baselines
   explícitamente como representantes de cada lado del trade-off (ya no agrupa a CVAE
   bajo una etiqueta que no le corresponde).

El párrafo 2 (arquitectura) y el resto del párrafo 3 (resultados, cierre) quedan
**exactamente iguales al original** — se descartó la versión más elaborada de §22.3
(motivación extendida, mecanismo técnico detallado, quitar "outperforms") por decisión
explícita del usuario.

**Nota pendiente, sin resolver**: con el alcance de §21 (RULE-GAN sí completa el
pipeline de simulación reutilizando código existente, no es *future work*), el
título *"Enhanced What-if Process Simulation"* ya no necesita suavizarse — la
preocupación de §18.6/20.6 queda resuelta automáticamente por la corrección de
alcance de §21, no hace falta tocar el título.

### 23.2 Tabla 1 — versión final

Iteración conjunta sobre la Tabla 1 del paper (capacidades de los frameworks
existentes). Se generalizó la columna de 4 sub-columnas de "Generated Output"
(`PM as-is`/`PM to-be`/`PMS as-is`/`PMS to-be`) a 3 (`Process Modeling`/`PSM`/
`Synthetic Log`), y se corrigieron 3 inconsistencias en el camino:

1. **CVAE**: `Analytical perspective` corregido de *"Predictive / simulation"* a
   *"Predictive"* — se contradecía con su propio `PSM = ✗` en la misma fila (CVAE
   nunca simula, confirmado en §18.2).
2. **PURPLE**: `PSM` ahora anotado como `✓asis / ✓tobe` (antes un ✓ suelto) — el texto
   del related work confirma que simula ambos escenarios, no solo uno.
3. **Dynamics**: `Synthetic Log` corregido de ✗ a **✓** — al generalizar la columna
   (ya no es específicamente "AS-IS"), quedó claro que Dynamics sí produce un log
   sintético como artefacto intermedio (el *Constrained LSTM Hallucinator* genera la
   secuencia de actividades TO-BE, módulo ③ de la Fig. 2) — es el mismo tipo de
   artefacto que produce Rule-GAN en su propio módulo ③, la diferencia entre ambos la
   captura la columna `Trace Diversity`, no la existencia del log en sí.

**Nota de baja confianza, sin resolver**: `PURPLE` con `Synthetic Log = ✗` y
`Process Modeling = ✗` no se pudo verificar contra el paper original de PURPLE (no se
ha leído directamente, solo lo que cita el borrador de RULE-GAN) — queda como
supuesto razonable, no como hecho confirmado con la misma solidez que el resto de la
tabla.

LaTeX final (requiere `\usepackage{makecell}` en el preámbulo para las celdas de dos
líneas `asis`/`tobe`):

```latex
%
\begin{table*}[ht!]
\vspace{-2em} % reduce space before table content
\centering
\renewcommand{\arraystretch}{1.3} % Le da un poco más de espacio/aire a las filas
\large 
\caption{Capabilities of existing frameworks for process simulation and what-if analysis}
\label{tab:comparison_matrix} 
\resizebox{\textwidth}{!}
{%
\begin{tabular}{M{3.5cm} M{2.5cm} M{3cm} M{2.5cm} M{2.5cm} M{2.8cm} M{2.2cm} M{2.8cm}}
\toprule
\multirow{2}{*}{\textbf{Approach}} 
    & \multirow{2}{=}{\textbf{Trace Diversity}}
    & \multirow{2}{=}{\textbf{Expressiveness in the condition}} 
    & \multirow{2}{*}{\textbf{Dimension}} 
    & \multicolumn{3}{c}{\textbf{Generated Output}} 
    & \multirow{2}{=}{\textbf{Analytical perspective}} \\ 
    \cmidrule(lr){5-7}
    & & & & \textbf{Process Modeling} & \textbf{PSM} & \textbf{Synthetic Log} &  \\ 
\midrule

Fast Synthetic\cite{fastSynthetic} & \xmark & \xmark & Data / Flow & \xmark & \xmark & \cmark & Descriptive \\ 
ProcessGAN\cite{10.1145/3687464} & \xmark & \xmark & Flow & \xmark & \xmark & \cmark & Descriptive \\ 
PURPLE\cite{purple} & \xmark & \xmark & Flow / Resources & \xmark & \makecell{\cmark asis \\ \cmark tobe} & \xmark & Descriptive \\ 
Dynamics\cite{10.7717/peerj-cs.2094} & \xmark & \cmark Declare & Flow & \makecell{\cmark asis \\ \cmark tobe} & \cmark What-if scenarios & \cmark & Predictive / simulation \\ 
CVAE\cite{CVAE} & \cmark & \xmark Binary & Data / Flow & \xmark & \xmark & \cmark & Predictive \\ 
\midrule
Rule-GAN & \cmark & \cmark Declare & Flow & \makecell{\cmark asis \\ \cmark tobe} & \cmark What-if scenarios & \cmark & Predictive / simulation \\ 
\bottomrule
\end{tabular}
}
\end{table*}
```

### 23.3 Estado

Abstract y Tabla 1 acordados y documentados. Pendientes generales sin cambios:
análisis de variantes (§17.2.1, sigue siendo el paso técnico más urgente), conectar
`_run_gan_pipeline` con los módulos ②④⑤ (§21.1), propagar la precisión
secuencias-vs-actividades (§22.2) a Background/Introduction cuando se revisen a
fondo, y verificar `PURPLE` contra su paper original si se consigue acceso a él.

---

## 24. Abstract — versión final (2026-08-10)

### 24.1 Contexto

Tras §23.1, el abstract siguió puliéndose en varias vueltas rápidas más
(reformulación del gap en términos de "reaches full process simulation but remains
confined to replicative behavior" / "generates counterfactual behavior but stops
at the log level" — el mismo par conceptual de siempre, expresado de forma más
directa). El usuario pidió una lectura objetiva del resultado ensamblado.

### 24.2 Revisión objetiva — hallazgos

1. **Fortaleza real**: por primera vez, un solo hilo conceptual
   (replicative/counterfactual, simulación/nivel-de-log) corre sin interrupción
   desde el párrafo 1 hasta el cierre del párrafo 3 — el problema, la solución y
   los baselines se describen exactamente en los mismos términos.
2. **Ambigüedad real encontrada**: el párrafo 3 presentaba *"Evaluation follows a
   multidimensional suite: [CONF, 2GD, RED, CTD]"* como si aplicara por igual a
   ambos baselines, cuando por diseño (§21.2) la comparación contra el LSTM es
   **a nivel de simulación completa** (métricas de desempeño what-if) y la
   comparación contra CVAE es **a nivel de log generado** (las 4 métricas
   nombradas). Corregido — ver §24.3.
3. **Riesgo ya conocido, reconfirmado**: *"significantly outperforms both
   baselines"* sigue sin respaldo empírico (Sección 6 vacía, sin resultados
   reales todavía). No se tocó la frase — el usuario ya había decidido
   conservarla — pero queda marcada como pendiente de verificar contra
   resultados reales antes del envío final.
4. **Detalle menor, sin resolver**: `"restriction"` (párrafos 2-3) y
   `"business rules"` (párrafo 2) se usan como sinónimos sin unificarse
   explícitamente — dejar para la pasada de consistencia terminológica general.

### 24.3 Texto final acordado

Párrafos 1 y 2 sin cambios respecto a la última iteración. Párrafo 3 corregido
para que cada baseline quede atado a su propio protocolo/nivel de evaluación, en
vez de implicar una única batería de métricas compartida:

```latex
\begin{abstract}
What-if process simulation is essential to evaluate the impact of hypothetical changes for process improvement. However, current LSTM-based architectures suffer from structural rigidity due to their autoregressive nature: because generation proceeds by continuing the historical prefixes on which the model was trained, the resulting synthetic logs remain largely replicative, reproducing variations of already-observed patterns rather than genuinely novel, counterfactual process behaviors that are logically valid yet absent from the historical data. Existing approaches reflect this same divide: those that reach full process simulation are, so far, confined to replicative behavior, while those capable of generating counterfactual behavior stop at the log level, without validating its simulated impact. What remains missing---and what this paper addresses---is an approach that generates counterfactual process behavior and carries it through to a validated process simulation.
%
This paper proposes a rule-guided deep learning architecture that synergizes Generative Adversarial Networks (GANs) with DECLARE declarative constraints: the GAN decouples sequence generation from fixed patterns to foster diversity, while DECLARE constrains the generative space to ensure synthetic traces adhere to the imposed business rules. The resulting synthetic log then feeds a process simulation model, validating the restriction's operational impact as an actual what-if scenario rather than at the log level alone.
%
The proposed framework is benchmarked against two complementary baselines, each evaluated at the level at which it operates: a declarative-constraint-guided LSTM generator, which reaches full process simulation but remains confined to replicative behavior, is compared end-to-end through the full simulation pipeline on what-if performance metrics; a conditional variational autoencoder, which generates counterfactual behavior but stops at the log level, is compared directly on the generated event logs using a multidimensional evaluation suite---conformance scores for logical consistency, 2-Gram Distance (2GD) for structural fidelity, and Relative Event Distribution (RED) with Cycle Time Distribution for temporal realism. Preliminary results on synthetic and real-world event logs demonstrate that our approach significantly outperforms both baselines in generating novel, non-repetitive, yet strictly compliant process behaviors. This hybrid approach closes the gap between counterfactual generation and validated simulation, enabling more robust and expressive what-if analysis.
\end{abstract}
```

Único cambio de contenido respecto a la versión que el usuario compartió: la
oración de las 4 métricas ahora cuelga explícitamente de la comparación con CVAE;
la comparación con el LSTM se describe como "end-to-end... what-if performance
metrics" sin nombrar esas 4 métricas ahí. Nada más se modificó.

### 24.4 Estado

Abstract cerrado en esta iteración (pendiente de confirmación final del usuario
tras leer §24.3). Pendientes sin cambios respecto a §23.3, más dos nuevos:
- Antes del envío final, verificar que "significantly outperforms both baselines"
  esté respaldado por resultados reales (Sección 6 sigue vacía).
- En la pasada de consistencia terminológica general, unificar
  `"restriction"`/`"business rules"` en un solo término.

---

## 25. Abstract — terminología definitiva y corrección del mecanismo causal (2026-08-10/11)

### 25.1 Búsqueda de vocabulario: "replicative/counterfactual" descartado, se exploran alternativas

El usuario indicó que "replicative"/"counterfactual" (acordado en §18.3) no le convencía.
Se investigó de nuevo la literatura (búsqueda web dedicada) para nombrar el par
"solo genera lo visto en el log" vs. "genera comportamiento nuevo":

- **Hallazgo principal**: *generalization* vs. *overfitting* es terminología formal y
  establecida en process mining — una de las cuatro dimensiones de calidad de Buijs,
  van Dongen y van der Aalst (2014), *"Quality Dimensions in Process Discovery"*:
  *"Generalization indicates how well the model can support unforeseen traces."*
  Sin colisión conocida con vocabulario DECLARE/MINERful.
- Precedente casi idéntico: *"Adversarial System Variant Approximation to Quantify
  Process Model Generalization"* (Theis & Darabi, arXiv:2003.12168) — usa un GAN para
  generar "unseen/unobserved realistic variants" con el propósito explícito de
  cuantificar *generalization*.
- Vocabulario operacional del propio CVAE (Graziosi et al., arXiv:2411.02131): hablan
  de *"trace variants"* y miden en su Tabla III cuántas variantes generadas "already
  appear in the training or test sets" vs. cuántas son nuevas — concepto paraguas:
  *"variability"*.

Con esa base se probaron, en orden, tres formulaciones para el abstract:
1. `generalization` / `overfitting` (respaldo formal fuerte, pero el usuario lo sintió
   poco natural en prosa).
2. `generates unseen behavior` / `can only generate seen behavior` (lenguaje llano,
   sin jerga, sin riesgo de colisión — el paso intermedio).
3. **`enhancing change` / `restrictive change`** — la formulación final. Antes de
   fijarla, se le recordó al usuario el hallazgo de §18.3: `"restrictive"` ya tiene un
   significado distinto y establecido en subsumption DECLARE/MINERful (una restricción
   es "más restrictiva" cuando acota más el espacio de comportamiento válido — nada
   que ver con "comportamiento ya visto"). **El usuario, informado del riesgo,
   decidió proceder de todas formas** (`AskUserQuestion`, opción elegida:
   "restrictive / enhancing change"). Es una decisión consciente y documentada, no un
   descuido — si en el futuro un revisor señala esta colisión, la traza de por qué se
   adoptó a pesar del riesgo conocido está aquí.

Definición fijada la primera vez que aparecen los términos en el abstract (para
contextualizar al lector, tal como pidió el usuario): *"restrictive changes ---
reproducing already-observed trace variants --- rather than enhancing changes:
behavior that is logically valid yet absent from the historical data."*

**Nota sin resolver**: el párrafo 2 sigue usando *"the restriction's operational
impact"* (refiriéndose a la constraint DECLARE impuesta) — un uso distinto de
`restrictive change` del párrafo 1. No es la misma colisión que la de DECLARE/MINERful,
pero son palabras parecidas con significados distintos dentro del mismo abstract;
queda para la pasada general de consistencia terminológica de §24.4.

### 25.2 Poda de lenguaje decorativo y párrafo de baselines más conciso

A pedido del usuario, se quitaron intensificadores/adjetivos sin contenido a lo largo
del abstract: `"largely"`, `"variations of"` (redundante junto a "trace variants"),
`"novel"` (redundante junto a "unseen"/"absent from the historical data"),
`"synergizes"` → `"combines"`, `"actual"` (what-if scenario), y — de forma notable —
**`"significantly"`** en "outperforms both baselines", con lo cual de paso queda
resuelto el pendiente de §24.4 sobre esa frase sin respaldo empírico (ya no reclama
significancia estadística que no existe todavía).

El párrafo de baselines (antes el más largo, cuatro oraciones) se acortó dos veces a
pedido explícito del usuario. La simplificación clave: ya no hace falta repetir *por
qué* cada baseline se evalúa a su nivel (esa lógica quedó establecida en el párrafo 1),
así que el párrafo 3 solo nombra los dos baselines y a qué nivel se comparan, sin
reargumentar el motivo. Quedó en dos oraciones, conservando la distinción de los dos
niveles de evaluación fijada en §24.

### 25.3 Coherencia del párrafo 1: "this same divide" era un salto lógico

El usuario notó que el párrafo 1 mencionaba overfitting/generalización (problema de
*generación*) y luego saltaba a hablar de simulación como si fuera "la misma
división" sin haberla planteado antes. Corrección: se sembró la dependencia de la
simulación respecto a la calidad del log desde la primera oración, y se reemplazó
`"Existing approaches reflect this same divide"` por `"This generation-level
limitation carries over into simulation"` — nombra explícitamente que el problema de
simulación es una *consecuencia* del problema de generación, no el mismo problema.

### 25.4 Verificación técnica: "due to their autoregressive nature" no se sostenía

El usuario pidió una opinión objetiva sobre si es válido atribuir la limitación del
LSTM a su "naturaleza autoregresiva". Análisis, verificado contra el código real:

- **La generación autoregresiva no es, por sí sola, incapaz de producir secuencias
  nuevas** — GPT y todo LLM autoregresivo generan constantemente texto nunca visto en
  entrenamiento. Si "autoregressive nature" fuera la causa, ningún modelo autoregresivo
  podría generar nada nuevo.
- **Verificado en el código real** (`GenerativeLSTM/model_prediction/event_log_predictor.py`,
  traído del submódulo vía GitHub — no está inicializado localmente en este branch,
  commit `26767476e5b3b31e5cb115fa0ca0d734bfd04195`): la generación **no continúa un
  prefijo histórico real**. Arranca desde n-gramas en cero y predice paso a paso
  muestreando de la distribución aprendida (`argmax` o elección aleatoria) — la
  arquitectura sí podría, en principio, producir secuencias no vistas.
- **La causa real y defendible es el objetivo de entrenamiento**: maximum-likelihood/
  teacher-forcing directamente sobre el log histórico, que concentra la distribución
  aprendida en los patrones más frecuentes — acentuado bajo decodificación greedy/argmax
  (la variante `'Rules Based Arg Max'` que de hecho usa este pipeline). Fenómeno bien
  documentado: Holtzman et al., *"The Curious Case of Neural Text Degeneration"*
  (ICLR 2020) — entrenar/decodificar por máxima verosimilitud produce texto repetitivo
  y de baja diversidad, incluso en modelos como GPT-2; se soluciona con nucleus
  sampling, no cambiando la arquitectura.
- El contraste arquitectónico real y válido contra el GAN no es "autoregresivo vs. no",
  sino: LSTM predice paso a paso condicionado en el log vía MLE; el GAN genera la traza
  completa de una vez desde ruido latente, entrenado adversarialmente (no por MLE).

**Corroboración empírica independiente encontrada**: Singh, Bettouche & Fischer
(ACIT 2024 IEEE), *"Synthetic Training-Data Generation for ML-based Process Mining
Tools"* — compara LSTM vs. GAN (Transformer encoder) generando logs BPI 2012 y
helpdesk, sin restricciones DECLARE ni simulación. Tabla III (secuencias únicas):
LSTM produce muchas menos secuencias genuinamente nuevas que el GAN (BPI: 28 vs. 255;
helpdesk: 59 vs. 169), y los autores lo describen como *"conservatism... replicating
existing patterns without much novelty"* vs. *"GAN surpass[ing] LSTM in generating
diverse and novel data"*. **Buena evidencia empírica corroborante, pero no atribuyen
esto a "autoregressive nature"** — describen la generación LSTM igual que el código de
este proyecto (autoregresiva estándar), sin culpar la arquitectura por el
conservadurismo. Además, reportan que su LSTM llega a loss de entrenamiento/validación
cercano a cero "indicating effective generalization without overfitting" y aun así es
conservador — reforzando que la causa es el objetivo de entrenamiento/decodificación,
no "overfitting" ni "autoregresión" en sí. Matiz honesto a no ignorar: la varianza de
secuencia del LSTM en ese paper coincide con la varianza real del proceso (fiel), y la
del GAN la supera (se excede) — no es unilateralmente "LSTM rígido, GAN mejor" en todos
los ángulos. Otro matiz honesto de los propios autores, útil como gancho para RULE-GAN:
reconocen que no verificaron si las secuencias nuevas del GAN son *válidas/plausibles*,
solo que son numéricamente distintas — hueco que el mecanismo DECLARE de RULE-GAN sí
cierra.

**Corrección aplicada al abstract**: la oración causal del párrafo 1 se reescribió de
*"Current LSTM-based architectures suffer from structural rigidity due to their
autoregressive nature"* a *"Current LSTM-based architectures are trained to maximize
the likelihood of the next activity conditioned on the historical log, which biases
generation toward frequently observed continuations"* — ata la causa al objetivo de
entrenamiento (verificado y respaldado por Holtzman et al. 2020 y por el hallazgo
empírico de Singh et al. 2024), no a la arquitectura autoregresiva en sí.

### 25.5 Abstract — texto final (última versión aprobada por el usuario)

```latex
What-if process simulation is essential to evaluate the impact of hypothetical changes for process improvement. Current LSTM-based architectures are trained to maximize the likelihood of the next activity conditioned on the historical log, which biases generation toward frequently observed continuations: the resulting synthetic logs are confined to restrictive changes---reproducing only already-observed trace variants---rather than enhancing changes: behavior that is logically valid yet absent from the historical data. This generation-level limitation carries over into simulation: existing approaches that reach full process simulation remain confined to restrictive changes, while approaches capable of enhancing changes validate them only at the log level, without carrying them through to simulation. What remains missing---and what this paper addresses---is an approach that generates enhancing changes and carries them through to a validated process simulation.
%
This paper proposes a rule-guided deep learning architecture that combines Generative Adversarial Networks (GANs) with DECLARE declarative constraints: the GAN decouples sequence generation from fixed patterns to foster diversity, while DECLARE constrains the generative space to ensure synthetic traces adhere to the imposed business rules. The resulting synthetic log then feeds a process simulation model, validating the restriction's operational impact as a what-if scenario rather than at the log level alone.
%
The proposed framework is benchmarked against a declarative-constraint-guided LSTM generator, compared end-to-end through the simulation pipeline, and a conditional variational autoencoder, compared directly on generated event logs using conformance scores, 2-Gram Distance (2GD), and Relative Event Distribution (RED) with Cycle Time Distribution. Preliminary results on synthetic and real-world event logs show that our approach outperforms both baselines in generating non-repetitive, compliant process behaviors, closing the gap between enhancing changes and validated simulation.
```

### 25.6 Estado

Abstract aprobado por el usuario en esta forma. Pendientes:
- Propagar el par `restrictive change`/`enhancing change` (con su definición en la
  primera aparición) a Introduction/Related Work/Background cuando se revisen a fondo.
- Resolver el uso duplicado de `"restriction"` (párrafo 2, sentido distinto a
  `restrictive change`) en la pasada general de consistencia terminológica.
- Evaluar si citar a Singh et al. (2024) y/o Holtzman et al. (2020) en Related Work /
  Background como respaldo directo de la premisa del abstract.
- El resto de pendientes de §23.3/§24.4 sin cambios.

---

## 26. Búsqueda dirigida de estado del arte (diversidad + expresividad) y cierre de
    Related Work / CCS (2026-09-03/04)

### 26.1 Contexto

El tutor pidió volver a buscar en el estado del arte enfocándose únicamente en dos
ejes: diversidad de trazas y expresividad de la condición/restricción impuesta al
generador. Se diseñó estrategia de búsqueda (dos búsquedas separadas por eje + una
de intersección) y luego se analizaron varios papers candidatos encontrados por el
usuario en bases de datos (Scopus/ACM/IEEE/Information Systems).

### 26.2 Estrategia de búsqueda definida

Dos clusters de términos (diversidad: `"trace diversity"`, `"novel/unseen trace
variant*"`, `"generalization"` + `"process mining"`; expresividad: `"declarative
process constraint*"`, `"DECLARE constraint*"`, `"conditional/controllable
generation"`, `"business rule*"`), siempre en AND con un ancla de dominio
(`"process mining"`/`"event log*"`/`"business process"`) para evitar ruido de otros
campos. Bases recomendadas: Scopus, Web of Science, IEEE Xplore, ACM DL, Google
Scholar (búsquedas separadas por eje, no combinadas), más revisión manual de
venues (BPM, ICPM, CAiSE, ER, *Information Systems*, *Process Science*) porque el
campo está disperso y varios hallazgos relevantes de esta sesión no aparecerían con
keyword search solo (preprints de arXiv, journals nuevos).

**Lección de ruido confirmada con un caso real**: Armas-Cervantes, Dumas, La Rosa,
Maaradji, *"Local Concurrency Detection in Business Process Event Logs"* (ACM TOIT
2019) — descartado. Es un paper de discovery/conformance (oráculos de concurrencia
local vs. global), no de generación. Usa **"over-generalization"** de forma
prominente y cita a van der Aalst et al. 2008 (underfitting/overfitting) — el mismo
linaje terminológico que ancla el abstract de RULE-GAN — pero en sentido **inverso**
al deseado: ahí "generalization" es algo a evitar (el oráculo global afirma
concurrencia sin respaldo), no algo a maximizar. Confirma que `"generalization"` +
`"process mining"` sin más filtro trae falsos positivos reales, no solo teóricos.

### 26.3 Papers evaluados — veredictos

**Donadello, Maggi, Patrizi, Tessaris, Zorzi (2026), *"Flexible event log
generation using answer set programming"*, Information Systems 139, 102714
(`\cite{DONADELLO2026102714}`) — SÍ relevante, incorporado.**
Generador de logs vía ASP (lenguaje PosLan) diseñado explícitamente para
diversidad (Sección 4.5, "Controlling the variability") y expresividad más amplia
que DECLARE (correlaciona control-flow con datos/tiempo). Hallazgo más valioso:
confirma, desde un paradigma **simbólico** (no neuronal), el mismo fenómeno que
Holtzman et al. 2020 y Singh et al. 2024 — la heurística de generación *por
defecto* (aquí, del solver Clingo) produce baja diversidad, hace falta un
mecanismo dedicado para corregirlo. Tercera confirmación independiente,
cross-paradigma, del mismo mecanismo.
- **Autocorrección importante**: se propuso inicialmente marcar a PosLan como
  `✓ Enhancing Changes` en la Tabla 1, pero el usuario cuestionó el chulo y, al
  revisar de nuevo, la marca no se sostenía: (a) en su caso de uso principal PosLan
  genera desde una especificación manual, no desde un log histórico, así que el eje
  restrictive/enhancing no aplica limpio; (b) en su único experimento que sí parte
  de un log real (RQ4, minando Declare con RuM/MINERful), hace estructuralmente lo
  mismo que Dynamics (minar restricciones + generar secuencias nuevas que las
  satisfagan) — marcarlo distinto sería inconsistente con cómo está marcado
  Dynamics (`✗ Restrictive Changes`); (c) su métrica de "diversidad" es distancia
  Hamming/Levenshtein *entre las trazas generadas*, no novedad *respecto al log
  histórico* (la métrica estilo Tabla III de CVAE) — son conceptos relacionados
  pero distintos. **Decisión final: no se agregó fila de PosLan a la Tabla 1**
  (varias columnas de la tabla no aplican bien a su propósito — testing de
  clasificadores PPM, no simulación de procesos — y forzarlo generaría el mismo
  tipo de "conceptos metidos con calzador" que los revisores del Paper 1 ya
  señalaron como problema). Se cita solo en prosa, con una oración breve, como
  evidencia cross-paradigma del problema de diversidad — ver texto final en §26.4.

**Paper sobre generación/especialización de modelos Declare ground-truth para
evaluar algoritmos de discovery/conformance (no compartido el nombre exacto en la
conversación, solo el abstract) — NO relevante para esta búsqueda, pero
importante para otro propósito.**
Genera **modelos** Declare sintéticos (no trazas/logs) para benchmarking de
algoritmos de discovery/conformance checking — unidad de análisis y propósito
distintos a los de RULE-GAN. Sí trae un hallazgo relevante: usa
**"specialization"/"generalization"** de modelos Declare en el sentido formal
exacto de subsumption ya documentado en §18.3 (`ChainSuccession` más restrictiva
que `Succession`, etc.) — confirma que el riesgo de colisión terminológica con
"restrictive change"/"enhancing change" (aceptado conscientemente por el usuario
en §25.1) es real y activo en literatura reciente. **Guardado como candidato de
cita** para cuando se escriba la nota de desambiguación pendiente (aún no
redactada) que aclare que "restrictive"/"enhancing" en RULE-GAN se refieren al
comportamiento generado respecto al log histórico, no a la relación formal de
subsumption entre modelos Declare.

### 26.4 Related Work — versión final reorganizada en los dos hilos del abstract

El tutor pidió que el Related Work se organizara explícitamente en los dos hilos
argumentativos del abstract: restrictive changes vs. enhancing changes. Se
reestructuró moviendo a Dynamics (antes emparejado con CVAE en un párrafo de
"trade-off") al bloque de los cuatro enfoques restrictivos (Fast Synthetic,
ProcessGAN, PURPLE, Dynamics), dejando a CVAE como el único caso "enhancing"
encontrado en la literatura revisada, con el aparte de PosLan en medio como
evidencia cross-paradigma. Texto final:

```latex
\section{Related Work}
\label{sec:relatedWork}
While approaches such as \cite{spatial-terminal} and \cite{gama} focus on predictive monitoring and trace diagnostics to analyze performance and anomalies respectively, limiting themselves to the current (AS-IS) behavior, generative models enable a valid exploration of the process through the creation of unobserved behaviors.

As summarized in Table \ref{tab:comparison_matrix}, recent literature in the context of synthetic event generation is dominated by approaches whose generative behavior remains \textit{restrictive}, confined to reproducing patterns already present in the historical log. For instance, ProcessGAN \cite{10.1145/3687464} employs a Conditional GAN (CGAN) architecture---combining a Transformer-based generator with a Time-aware Self-attention discriminator---to output privacy-preserving synthetic event logs that replicate underlying data distributions. Conversely, Fast Synthetic \cite{fastSynthetic} utilizes Deterministic Finite Automata (DFA) coupled with graph algorithms to output deterministic synthetic event logs explicitly tailored for system stress testing. Furthermore, PURPLE \cite{purple} relies on Transition Systems to output \textit{as-is} or \textit{to-be} process simulations, depending on the manual adjustment of predefined input parameters. Even \cite{10.7717/peerj-cs.2094}, which combines an LSTM algorithm with a data-driven simulation engine and offers superior expressiveness by formally defining complex logic through manually specified DECLARE constraints, remains restrictive in practice, suffering from the structural rigidity and repetitive outputs typical of standalone LSTM applications. Despite their architectural and expressive differences, these four approaches \cite{10.1145/3687464}, \cite{fastSynthetic}, \cite{purple}, and \cite{10.7717/peerj-cs.2094} share a common limitation: their evaluation of \textit{what-if} scenarios relies on implicit input modifications, intrinsically restricting their generative capabilities to previously observed behaviors.

This diversity problem is not limited to neural architectures. Symbolic approaches based on Answer Set Programming \cite{DONADELLO2026102714} show the same issue: their default search strategy generates traces that are too similar to each other, and dedicated mechanisms are needed to make them more diverse. However, these approaches only generate event logs for testing predictive process monitoring models; they do not address process simulation.

In contrast, only \cite{CVAE} exhibits \textit{enhancing} generative behavior. Its architecture integrates an LSTM with embeddings and linear functions within a Conditional Variational Autoencoder (CVAE) setup. By sampling from a learned latent space rather than continuing observed prefixes, this stochastic approach promotes greater behavioral diversity in event log generation. However, it is constrained to simple binary conditioning, thereby lacking the formal expressiveness required for nuanced \textit{what-if} evaluations, and its evaluation stops at the log level without addressing process simulation.

RULE-GAN closes this gap by combining both threads reviewed above: enhancing generative behavior and formal expressiveness. RULE-GAN builds on Dynamics' existing architecture \cite{10.7717/peerj-cs.2094}, replacing only its restrictive LSTM generator with an enhancing GAN that still follows the same DECLARE rules. This way, RULE-GAN not only generates diverse, previously unseen process behavior, but also measures its real impact on the process, using Dynamics' simulation pipeline, under an imposed rule---closing the loop that \cite{CVAE} leaves open at the log level.
```

La Tabla 1 (`tab:comparison_matrix`) no cambió de contenido en esta iteración (solo
se movió su explicación en el texto) y sigue sin fila de PosLan, por lo discutido
en §26.3.

### 26.5 Categorías CCS 2012 — RULE-GAN

Se descartó `General and reference` (categoría para surveys/material de
referencia transversal, no para una contribución técnica). Se seleccionaron y
verificaron dos categorías, generadas con la herramienta oficial de ACM
(https://dl.acm.org/ccs) para evitar inventar `concept_id`:

```latex
\begin{CCSXML}
<ccs2012>
<concept>
<concept_id>10010405.10010406.10010412</concept_id>
<concept_desc>Applied computing~Business process management</concept_desc>
<concept_significance>500</concept_significance>
</concept>
<concept>
<concept_id>10010147.10010257.10010293.10010294</concept_id>
<concept_desc>Computing methodologies~Neural networks</concept_desc>
<concept_significance>300</concept_significance>
</concept>
</ccs2012>
\end{CCSXML}

\ccsdesc[500]{Applied computing~Business process management}
\ccsdesc[300]{Computing methodologies~Neural networks}
```

`Business process management` (500, primaria) por ser la contribución de fondo
(BPM/what-if simulation); `Neural networks` (300, secundaria) por el mecanismo
técnico central (arquitectura GAN). El `concept_id` de `Neural networks` fue
generado y confirmado por el usuario directamente con la herramienta oficial de
ACM — no se inventó ningún valor.

### 26.6 Nota — contenido de GENESIS (Paper 1) mencionado en esta sesión, no documentado aquí

En esta misma sesión el usuario compartió, de paso, una iteración de la
Introducción y el abstract final de **GENESIS (Paper 1)** — un párrafo puente
"%%% PROBLEM" agregado entre Context y Related Work (nombrando explícitamente el
problema de 3 pasos: identificar un cambio candidato, incorporarlo al modelo, y
evaluar su impacto antes de implementarlo, en vez de prueba y error), y el abstract
final de GENESIS con estructura de 4 bloques. **Deliberadamente no se documentó ese
contenido en este archivo**, siguiendo la instrucción explícita del propio
`CLAUDE.md` de Paper 1: *"No mezclar contexto de ambos papers en el mismo
repo/documento."* Si se quiere conservar ese hallazgo, debe ir en la bitácora
propia de Paper 1 (su `CLAUDE.md`), no en este `CLOUD.md` de RULE-GAN.

### 26.7 Estado

Related Work de RULE-GAN reorganizado según pedido del tutor (hilos
restrictive/enhancing explícitos) y categorías CCS finalizadas y verificadas.
Pendiente: escribir la nota de desambiguación terminológica "restrictive/enhancing
change" vs. subsumption Declare (§26.3), y decidir si se agrega la cita del
paper de especialización de modelos Declare en esa nota.

---

## 27. Replanteamiento de la problemática (sesiones 2026-09-10 a 2026-10-14)

> ⚠️ **Esta sección invalida partes de §23–§26.** La premisa "el LSTM solo genera
> comportamiento ya visto (restrictive changes)" es **falsa** según la evidencia
> revisada (§27.3). La problemática, el abstract y la Tabla 1 se están reescribiendo
> sobre la base de §27.5. No usar los textos de §25.5/§26.4 sin revisarlos contra esta
> sección.

> 🔔 **RECORDATORIO — CoSMo (pedido explícito del usuario, 2026-10-14):** CoSMo
> (Oyamada et al., BPM 2024) **NO** será baseline de la evaluación (decisión del
> usuario), pero **SÍ debe mencionarse en el Related Work** con una línea que
> justifique por qué no se compara (no genera timestamps absolutos ni recursos → su
> salida no puede llevarse a Simod/simulación; se queda en el nivel de traza). Es el
> competidor más cercano (generador neuronal condicionado con DECLARE): omitirlo es la
> objeción más probable de un revisor de BPM. Ver §27.4.7.

### 27.1 Entregables intermedios de esta etapa

- **Diagrama del pipeline** (draw.io): `comentarios-cloud/RULE-GAN-pipeline.drawio`
  (v1, réplica de la Fig. 2 de Dynamics) y `comentarios-cloud/RULE-GAN-pipeline-v2.drawio`
  (v2, rediseñado para no parecerse al original: dos carriles AS-IS / what-if que
  convergen; verde = datos, azul = módulos reutilizados de Dynamics, naranja = único
  módulo nuevo de RULE-GAN). Copias en `Downloads`. LaTeX para insertarlo:
  `\begin{figure*}... \includegraphics[width=\textwidth]{RULE-GAN-pipeline-v2.png} ...
  \label{fig:rulegan-pipeline}`.
- **Estructura acordada del Proposed Approach** (5 subsecciones): 4.1 Overview,
  4.2 Problem Formalization, 4.3 Trace Generation via GAN, 4.4 Enforcing DECLARE
  Constraints on Generated Traces, 4.5 From Synthetic Log to Validated What-if
  Simulation. Se redactó un borrador de 4.1 (declara la relación con Dynamics en la
  primera oración; módulo ③ reemplazado, ①②④⑤ reutilizados). **Quedó en pausa** por el
  replanteamiento; su segundo párrafo usa el mecanismo MLE y "confined to restrictive
  changes", que hay que reescribir.
- **Arquitectura ganadora confirmada**: V4 (Transformer + Time2Vec + WGAN-GP, sin
  pérdidas auxiliares), implementada realmente en `GANTrainerV2` (`-m transformer_wgan`).
  Ver §5–§6 y §11.

### 27.2 Relectura de Dynamics (paper base) y verificación del código

**Hallazgo terminológico**: "restrictive" y "enhancing" son **definiciones del propio
Dynamics** (Def. 1 y 2) y describen **el cambio pedido respecto al log**, no una
propiedad del generador. Criterio operativo (derivación nuestra): restrictive = al menos
una traza del log ya cumple la regla (se podría lograr filtrando el log); enhancing =
ninguna traza la cumple. Dynamics soporta y evalúa **ambos** tipos.

Clasificación de los cambios evaluados en Dynamics (Tablas 4 y 6):

| Plantilla | Restrictive | Enhancing |
|---|---|---|
| Task required | RE `Task C`; PE `Settle Dispute With Supplier`; CDM `Evaluacion curso` | — |
| Task not allowed | RE `^Task C`; PE `^Ammend RFQ`; CDM `^Cancelar curso` | — |
| Directly follows | RE `Task B >> Task C`; PE `Send RFQ >> Analyze RFQ`; CDM `Radicar… >> Validar solicitud` | RE `Task A >> Task C`; PE `Choose best option >> Settle Conditions` |
| Eventually follows | RE `Task A >> * >> Task D`; PE `Create RFQ >> * >> Create Purchase Req.`; CDM `Radicar… >> * >> Visto Bueno…` | RE `Task C >> * >> Task A`; PE `Settle Conditions >> * >> Create Purchase Order` |

Salvedades: `required`/`not allowed` no son restrictive por naturaleza (dependen del
log); el propio paper se contradice sobre RE ("all changes are assumed as enhancing").

**Interpretación del error 27.4% (restrictive, n=8) vs 28.5% (enhancing, n=4)**: NO es
cumplimiento de la regla. Es la diferencia relativa entre el cycle time medio simulado
del modelo generado y el del modelo modificado a mano (ground truth). Reconstrucción:
|gen − manual| / manual (p.ej. PE: |241.81 − 495.13|/495.13 = 0.51). Métrica gruesa; el
propio paper propone EMD/MAE. Enhancing **nunca se validó en un log real**.

**Verificación del código** (`GenerativeLSTM/model_prediction/event_log_predictor.py`,
commit del submódulo `26767476…`, líneas 335–352; leído, no ejecutado): en la variante
por defecto `Rules Based Random Choice`, la siguiente actividad se elige **uniformemente
entre las candidatas que cumplen la regla, ignorando las probabilidades del LSTM**;
`evaluate_condition_list` evalúa si el prefijo **ya** satisface la regla, así que tras
cumplirla casi todo es candidato. Lectura (por confirmar): después de cumplir la regla el
control-flow sería casi una caminata aleatoria. **Esto corrige parcialmente §25.4**, que
solo verificó la ruta sin reglas.

**Implicación para nuestros experimentos**: la regla usada en RunningExample (§5) la
cumple el 77.25% de las trazas de train → es un cambio **restrictive**. **Ningún
experimento nuestro ha probado todavía un cambio enhancing.**

### 27.3 Hallazgo que reformula el gap: novedad vs. validez

Tabla III de CVAE (Graziosi et al. 2024): el baseline LSTM (DeepGenerator, Camargo 2019,
base del generador de Dynamics) genera **casi solo variantes nuevas**, mientras que del
15% al 77% de las variantes de CVAE ya están en train. Pero CVAE tiene **5% a >30% más
conformidad (CONF)** y mejor RED/CTD/2GD (su Fig. 2). Matiz: en Sepsis casi toda traza es
única, pero en Traffic Fines (200 variantes) el patrón se mantiene (LSTM 6% en train vs
CVAE 77%).

**Conclusión**: el LSTM **sí** genera comportamiento nuevo (contra la premisa anterior),
pero de **menor calidad** (menos conforme y menos fiel). El gap defendible es un
**trade-off novedad–validez**, no "el LSTM no genera comportamiento nuevo". Con la
definición propia de enhancing change ("logically valid yet absent from the historical
data"), el comportamiento nuevo pero inválido no cuenta como enhancing: es ruido.

Cautela: la baja conformidad está medida por CVAE sobre el LSTM **sin restricciones**, no
sobre el LSTM de Dynamics → hay que confirmarla con nuestro propio diagnóstico.

### 27.4 Estado del arte revisado paper por paper (con correcciones a la Tabla 1)

Preguntas aplicadas a cada uno: entrada, salida, tecnología, dimensiones, ¿genera
comportamiento y de qué tipo?, métricas, analítica, aplicaciones.

**27.4.1 Fast Synthetic (Bergami, GRADES-NDA 2023).** Entrada: modelo Declare
data-aware (12 plantillas) + nº de trazas y longitudes; **no usa log**. Tecnología:
autómatas (LTLf→DFA vía FLLOAT, poda, join conjuntivo de grafos) + recorrido
BoundedBFS/FastDepthGT con Min Coin Change. Salida: log XES/TSV sin timestamps ni
recursos. Métricas: solo tiempo de ejecución. Analítica: ninguna. Aplicaciones: probar
algoritmos de minería (ground truth conocido), análisis visual, conformance
probabilístico. **Correcciones**: el Related Work dice "deterministic" y "stress testing"
(falso); en la Tabla 1 `Expressiveness ✗` es incorrecto (su entrada ES Declare) y
`Behavior: Restrictive` no aplica (no aprende de un log).

**27.4.2 ProcessGAN (Li et al., ACM TKDD 2024).** Entrada: log real para entrenar; para
generar, ruido + duración total. Tecnología: CGAN con generador Transformer **no
autorregresivo**, discriminador con self-attention temporal, Gumbel-softmax, pérdidas
auxiliares. Salida: actividad + timestamp por evento + atributos de caso regenerados;
sin recursos. Métricas: estadísticas, clasificador de realismo, revisión experta; **no**
mide conformidad, novedad ni privacidad. No anonimiza atributos: genera desde ruido y
argumenta privacidad **sin evaluarla** (riesgo de memorización; las duraciones se copian
del log real). Inicio absoluto = momento de ejecución del modelo. **Correcciones**: no
evalúa what-if (no debe agruparse en "evaluación de what-if por modificaciones
implícitas"); `Behavior: Restrictive` no es defendible (afirma lo contrario); "privacy-
preserving" → "aimed at privacy-preserving". Es el precedente más cercano a nuestro
generador (Transformer no autorregresivo desde ruido).

**27.4.3 PURPLE (Burattin, Re, Rossi, Tiezzi — DKE 161, 2026).** Entrada: modelo BPMN
o Petri + parámetros del "propósito"; **no usa log**. Tecnología: métodos formales —
simulación guiada sobre un LTS construido desde la semántica formal, con log evaluator
(genera "pistas") y trace evaluator. Salida: **solo log sintético** (nombres de
actividad; timestamps = momento de registro). Métricas: cumplimiento del propósito
(cobertura de relaciones, error de frecuencias, MAE de probabilidades de ramificación,
% de ruido, costo de alineamiento) + tiempo. Analítica: ninguna propia. Aplicaciones:
validar y comparar algoritmos de descubrimiento, conformance y what-if por probabilidades
de ramificación. **Correcciones (confirman la nota de baja confianza de §23.2)**: el
Related Work dice "outputs as-is or to-be process simulations" (falso); Tabla 1:
`PSM ✓asis/✓tobe` → ✗, `Synthetic Log ✗` → ✓, `Flow/Resources` → Flow (+ costo).

**27.4.4 CVAE (Graziosi et al., arXiv 2411.02131, 2024; extensión en Process Science
2, art. 8, 2025).** Entrada: log + etiqueta binaria por traza calculada del log (p.ej.
reingreso en Sepsis, apelación en Traffic Fines). Tecnología: CVAE con encoder/decoder
LSTM (seq2seq); decoder autorregresivo con argmax, variabilidad desde el espacio latente.
Salida: log con actividades, timestamps y atributos de traza; sin recursos ni KPIs.
Métricas: RED, CTD, 2GD, CONF (solo sobre variantes nuevas), variantes en train/test,
tasa condicional. Analítica: ninguna sobre el proceso; what-if solo como ejemplo
cualitativo. **Correcciones**: "sampling from a latent space rather than continuing
observed prefixes" es impreciso; "Predictive" es discutible.

**27.4.5 PosLan (Donadello et al., Information Systems 139, 2026)** — ya citado (§26.3).
Entrada: modelo PosLan especificado a mano. Tecnología: ASP + Clingo. Salida: log
etiquetado (positivo/negativo). Métricas: tiempo, F1 de clasificadores PPM, variabilidad
Hamming/Levenshtein. Polo opuesto al LSTM: conforme por construcción, sin aprendizaje ni
simulación. Se mantiene solo en prosa.

**27.4.6 DeepSimulator (Camargo, Barón, Dumas, González-Rojas — Information Systems
117, 2023).** Antecesor directo de Dynamics (mismo grupo). Entrada: log real; what-if
editando el modelo descubierto (llegadas, orden, ramificación, quitar/**agregar
actividades** vía embeddings). Tecnología: híbrida — Split Miner + BPMN estocástico
para el control-flow, Prophet para llegadas, dos LSTM para tiempos de procesamiento y
espera. Salida: modelo de simulación híbrido + log simulado (actividad, inicio, fin).
Métricas: MAE de cycle time, EMD, AHT-EMD, DTW. Analítica: predictiva/what-if.
**Decisión**: no va en la Tabla 1 (fila casi igual a Dynamics). Recomendación: una
oración en el texto — **delega el control-flow a un modelo de procesos y usa DL solo para
tiempos**, lo que respalda implícitamente que el control-flow generado por LSTM no es
confiable.

**27.4.7 CoSMo (Oyamada, Tavares, Barbon Junior, Ceravolo — BPM 2024, LNCS 14940,
pp. 328–344; arXiv 2303.17879; código `raseidi/cosmo`).**
- Entrada: log real; se descubren reglas DECLARE (Declare4Py) y cada traza lleva un
  **vector binario Φ** (1 = cumple la regla). Para simular se toman los Φ del test y se
  **invierten** las reglas a cambiar (recetas reales + bit cambiado: mantiene realismo y
  diversidad). En los experimentos la selección de reglas es **automática** (cuartiles
  de frecuencia; Existence, Exclusive Choice, Chain Response + relacionadas; excluyen
  Negative Relations para evitar contradicciones). No hay interfaz de usuario descrita.
- Tecnología: **RNN condicionada** (parámetro aprendible K que liga Φ a la secuencia +
  residual), autorregresiva; **la condición se aprende en el entrenamiento** (a
  diferencia de Dynamics, que filtra en la decodificación).
- Salida: trazas (actividad + tiempo restante). **Sin timestamps absolutos, recursos,
  modelo de simulación ni KPIs.** El propio paper: "sequence prediction ... similar to,
  but not synonymous with, simulation".
- Métricas: weighted precision del cumplimiento de reglas (mediana Vanilla 58%, Original
  99%, Inverted 81%; Positive Relations cumplidas 0.65; cae fuerte en BPI17); MAE del
  tiempo restante (pérdida de entrenamiento). No mide novedad ni fidelidad.
- Limitaciones relevantes: el analista no fija un % de trazas que cumplan (Dynamics sí:
  `new_prop_cases`); solo puede invertir reglas **ya descubiertas** en el log
  (inferencia: no permite imponer una regla nunca observada); las reglas invertidas en
  su evaluación tienen frecuencia intermedia en el log → serían restrictive.
- Fila propuesta para Tabla 1 (si se incluye): Behavior ✗ (no medido; reglas
  observadas) · Expressiveness ✓ Declare (descubiertas) · Flow/Time · PM ✗ · PSM ✗ ·
  Synthetic Log ✓ (sin timestamps absolutos) · Predictive (nivel de traza).
- Nota: el ejemplo de su §4.3 tiene una inconsistencia (Existence(a) repetido; dice
  invertir Existence(c) pero invierte la 2.ª columna).

**Papers descartados en esta etapa**: Steady-state detection (no aplica a validez;
posible referencia para evaluación de simulación — período warm-up).

### 27.5 Problemática acordada (2026-10-14)

1. **Limitación de generación (novedad vs. validez)**: los generadores LSTM producen
   comportamiento nuevo, pero con baja conformidad con las restricciones implícitas del
   proceso (parte de lo "nuevo" es ruido). Refs: CVAE (Tabla III, Fig. 2); Singh et al.
   2024 (§25.4).
2. **Limitación de condicionamiento**: los generadores profundos tienen capacidad
   limitada para adaptar la distribución aprendida a condiciones específicas. Refs
   verificadas (§27.6): CVAE, DeepSimulator, CoSMo.
3. **Limitación de evaluación (simulación)**: los enfoques con mejor generación (CVAE,
   ProcessGAN, PosLan) se quedan en el nivel de log; los que simulan (Dynamics,
   DeepSimulator) dependen de un LSTM poco conforme o de un modelo de procesos rígido.
   Refs: PURPLE, ProcessGAN, Fast Synthetic.

**Gap**: no existe un enfoque que genere comportamiento **nuevo y válido**,
**condicionado por una regla declarativa**, y que lo lleve hasta una **simulación
validada**. (Dynamics condiciona y simula con LSTM poco conforme; CoSMo condiciona pero
se queda en el log; CVAE es más conforme pero con condición binaria y sin simulación.)

⚠️ **Frase descartada, NO usar**: "no approach learns to generate behavior conditioned on
expressive declarative constraints" — CoSMo lo hace.

### 27.6 Respaldo bibliográfico de la limitación 2 (citas textuales verificadas)

- **CVAE** (abstract): *"current DL generative models are limited in their ability to
  adapt the learned distributions to generate data samples based on specific conditions
  or attributes."* Respaldo empírico propio: Tabla IV (lstm2 en Sepsis: 38.3% vs 14.8%).
  Nota: CVAE no cita trabajos que demuestren la limitación; la afirma y la apoya en
  [13] Camargo 2021 (solo clasificación de familias), [16] Sohn 2015 y evidencia por
  ausencia (Tax 2017, Evermann 2017, Lin 2019, Mehdiyev 2017, Tax 2018, Camargo 2019,
  Taymouri 2020 — todos generan por prefijo sin condición).
- **DeepSimulator** (abstract): *"The drawback of DL models is that users cannot alter
  them for what-if analysis due to their black-box nature."*
- **CoSMo** (§1): DL models are *"often seen as black boxes, with no options for users to
  influence the simulation results"*; (§3) *"the complete dependence on randomness limits
  the flexibility of the user to control the simulated behaviors."* CoSMo atribuye la
  limitación a **Dumas (2021)**, "Constructing digital twins for accurate and reliable
  what-if business process analysis", BPM Workshops, CEUR 2938, pp. 23–27 — **no
  verificado por nosotros**.
- **No verificados / no usar como respaldo textual**: Camargo et al. 2021 PeerJ (su
  abstract no afirma la limitación); RIMS (Meneghello et al., ICPM 2023; texto no
  accesible); Mirza & Osindero 2014 (frase "no control on modes" no confirmada).

### 27.7 Búsqueda dirigida "validez del comportamiento generado" (pregunta 1)

Clusters: A) validez/conformidad, B) mecanismo de restricción (constrained generation,
constrained decoding, background/a-priori knowledge, DECLARE, LTLf), C) generación de
trazas (incluye suffix prediction y counterfactual), siempre con ancla de dominio.
**ScienceDirect**: máximo 8 operadores booleanos por campo, sin comodines; usar el campo
"Title, abstract or author-specified keywords" con consultas cortas (4 consultas
propuestas en la conversación). ScienceDirect solo cubre Elsevier → usar Scopus/Google
Scholar para Springer (BPM, CAiSE, ICPM, Process Science). Candidatos por verificar:
Di Francescomarino et al. BPM 2017 ("An eye into the future"); Buliga et al. CAiSE 2023
("Counterfactuals and ways to build them").

### 27.8 Abstract en reescritura (versión parcial, 2026-10-14)

```latex
%%% CONTEXTO ACTUAL
Event logs only record behavior that has already occurred, whereas evaluating a process change before its implementation requires behavior that has not. Trace generation bridges this gap, making it a key enabler of what-if process simulation in Business Process Management.
%%% RELATED WORK
Existing log generators serve diverse purposes, including data augmentation, privacy-preserving data sharing, benchmarking of process mining techniques, and the exploration of what-if scenarios. Among them, LSTM-based generators produce previously unseen behavior, but of lower quality, both in its compliance with process constraints and in its control-flow and temporal fidelity, while deep generative models in general remain limited in their ability to adapt the learned distribution to specific conditions.
%%% GAP
What is missing is an approach that generates new and valid behavior, conditioned on an imposed control-flow change, and carries it through to the evaluation of its impact on process performance.
```

Notas: "of lower quality" es comparativo a propósito (la evidencia de CVAE es relativa).
Pendiente: contribución, validación y resultados (~110 palabras disponibles para un
abstract de ~250).

### 27.9 Diseño de validación (acordado a alto nivel; se pule después)

- **Dos niveles**: (1) log generado — RED, CTD, 2GD, CONF; (2) simulación — impacto en
  métricas what-if.
- **Baselines**: CVAE y Dynamics. **CoSMo no se incluye** (decisión del usuario; ver
  recordatorio al inicio de §27).
- Propuestas pendientes de decidir al pulir la metodología:
  - agregar métricas de **cumplimiento de la regla**, **novedad** (variantes ausentes de
    train/test) y **novedad válida** (CONF solo sobre variantes nuevas) — sin ellas los
    resultados no sostienen la contribución;
  - separar (a) reproducción AS-IS (fidelidad vs. test) de (b) generación condicionada
    (RED/CTD/2GD vs. test no aplican; CONF debe excluir las reglas minadas que
    contradicen el cambio impuesto);
  - replicar el protocolo de Dynamics (RE y PE, mismos 6 cambios, modelo manual como
    verdad de referencia; error de cycle time + EMD/MAE);
  - pasar el log de CVAE por el mismo pipeline Simod + simulación (aísla el efecto del
    generador);
  - **protocolo hold-out** para enhancing changes con verdad de referencia real (retirar
    del entrenamiento las trazas que cumplen una regla y pedir al generador que las
    produzca);
  - restrictive vs. enhancing por separado, con el baseline trivial de filtrar el log
    para restrictive; ablación del GAN sin DECLARE; réplicas + prueba no paramétrica.

### 27.10 Decisión de diseño abierta (bloquea 4.4 del Proposed Approach)

Cómo impone RULE-GAN la regla DECLARE: (a) filtrado posterior sobre trazas generadas
(un revisor lo verá menos sofisticado que CoSMo, que aprende la condición), o (b) GAN
condicional con Φ como entrada. Decidir antes de redactar 4.4.

### 27.11 Pendientes

1. 🔔 Mencionar CoSMo en el Related Work y justificar su exclusión como baseline.
2. Corregir Related Work y Tabla 1 según §27.4 (Fast Synthetic, ProcessGAN, PURPLE,
   CVAE).
3. Terminar el abstract (contribución, validación, resultados).
4. Reescribir el 2.º párrafo del Overview (4.1).
5. Decidir §27.10.
6. Diagnóstico propio del LSTM de Dynamics: % de variantes nuevas, CONF sobre variantes
   nuevas, cumplimiento de la regla, RED/CTD/2GD, en RE y PE, contra el GAN.
7. Definir reglas enhancing (soporte 0% en el log) para cada log de evaluación.
8. Pendientes previos de §26.7 (nota de desambiguación terminológica).

---

## 28. Paper completo hasta Related Work, opción (d) y nuevas plantillas DECLARE (2026-10-15)

### 28.1 Estado del paper

Según el usuario, quedaron terminados abstract, introducción, background y related work
(texto final en el `.tex`, no copiado aquí). Decisiones de redacción tomadas en esta etapa:
- Abstract en bloques: contexto (los logs solo registran lo ocurrido; generar trazas es
  clave para what-if), related work (usos de generadores; LSTM con comportamiento nuevo
  "of lower quality"; capacidad limitada de condicionamiento), gap ("new and valid
  behavior, conditioned on an imposed control-flow change, carried through to the
  evaluation of its impact"), contribución (RULE-GAN reemplaza el generador LSTM de un
  pipeline what-if existente; "aims to favor new yet plausible behavior"), validación (dos
  niveles: log generado y simulación; baselines LSTM declarativo y CVAE).
- Introducción: BPM → generación de trazas y por qué importa su calidad en what-if
  (restrictive/enhancing definidos citando a Dynamics) → un párrafo con las tres
  limitaciones → gap + relación con Dynamics → propuesta con 4 etapas (change
  specification, adversarial training, guided generation, what-if simulation) → resultados
  abiertos → organización.
- Singh et al. (2024) se cita **solo** por la mayor diversidad del GAN; no respalda que el
  LSTM sea de baja calidad (dice lo contrario).
- Related Work en tres párrafos (no llegan a simulación; calidad; generación condicionada)
  + posicionamiento. **CoSMo quedó citado con la justificación de por qué no es baseline**
  (no genera timestamps absolutos ni recursos).
- Tabla 1 en LaTeX transcrita tal como la dejó el usuario; correcciones de contenido
  pendientes (ver §27.4 y la revisión de la conversación: Fast Synthetic sí recibe Declare;
  dimensiones; "Generation quality" con valores ✓/✗/—; Rule-GAN ✓ es hipótesis).
- Referencias nuevas verificadas o con BibTeX entregado: Dumas et al. 2018, van der Aalst
  2015 (survival guide, @incollection), Camargo 2020 (Simod), DeepSimulator 2023, Camargo
  2019 (LSTM), Camargo 2021 (PeerJ), CoSMo 2024, PALSYN 2025, Sommers et al. 2025,
  Padella et al. 2025 (arXiv), Tax 2017, Evermann 2017, Taymouri 2020, Singh 2024 (datos
  por completar).
- Paper nuevo detectado, por leer: **PNC-SYN** (Kuhn, Trinh, Grüger, Bergmann — CAiSE 2026
  Workshops): generador autorregresivo restringido en cada paso por una red de Petri.

### 28.2 Proposed Approach — módulos y decisión de diseño

Módulos acordados (alineados con las 4 etapas de la introducción): 4.1 Overview,
4.2 Problem statement, 4.3 Change specification (heredado), 4.4 Adversarial training
(nuevo), 4.5 Guided generation (nuevo), 4.6 What-if simulation (heredado).

**Hallazgo en `gan_predictor.py`**: la regla se impone por **muestreo con rechazo**
(presupuesto 10× casos). Funciona para restrictive changes, pero **falla para enhancing**:
un GAN entrenado donde la regla nunca se cumple casi nunca la genera.

**Opción adoptada por el usuario: (d) híbrida** — ajuste fino del generador con
`L_G = L_adversarial + λ·L_regla(φ)` (violación esperada de la regla calculada sobre las
salidas softmax del generador, p.ej. directly follows Σ_t p_t(A)(1−p_{t+1}(B)); existence
−log[1−∏_t(1−p_t(A))]) + rechazo final con `evaluate_condition` para cumplimiento exacto.
Generador base para la fracción sin cambio y generador ajustado para la fracción con cambio.
Riesgos: tensión crítico-regla (elegir λ con curva cumplimiento–plausibilidad),
aproximación de independencia, colapso de modos. Literatura a revisar: "semantic loss"
(Xu et al., ICML 2018) y "Definitely Maybe: Neuro-Symbolic PPM with Probabilistic
Declarative Knowledge" (DOI 10.1145/3810944).

Por confirmar en código: según la Fig. 2 de Dynamics, la simulación usa solo las
secuencias de actividades del log generado (tiempos/recursos vienen del AS-IS de Simod).

### 28.3 Repositorio de CVAE (`rgraziosi-fbk/cvae-process-mining`)

Contiene: datasets preprocesados con split TRAIN/VAL/TEST y columna `label`
(`deviant` = condición verdadera); pesos entrenados (ICPM 2024 y Process Science);
valores crudos de métricas por corrida (10 corridas: CONF, 2GD, RED, CTD, AED por
full/deviant/regular); scripts de evaluación; **un solo** log generado de ejemplo por
dataset (no los 10). Generan con la proporción de entrenamiento (Sepsis: 14.6% generado vs
14.5% train). La versión journal incluye brazos `PG_1`/`PG_2` (probablemente ProcessGAN —
por verificar).

Definiciones exactas de las condiciones (de `evaluation/recompute_labels_on_generated_data.py`):
BPIC2012_A = contiene `O_DECLINED-COMPLETE`; BPIC2012_B = `O_CREATED-COMPLETE` ≥ 2 veces;
Traffic Fines = contiene alguna de 5 actividades de apelación; Sepsis = `Return ER` con
espera ≤ 28 días desde el evento anterior (temporal → fuera de alcance).

### 28.4 Nuevas plantillas DECLARE implementadas (código)

En `support_modules/traces_evaluation.py`:
- **AtLeast / Existence(n)**: `at_least = A` + `min_occurrences = n` → `rule = 'atleast_<n>'`.
  Clave propia (no `path`) para que nunca se confunda con `required` (`path = A`).
  Guardas en `extract_rules`: el archivo debe tener **exactamente una** de `path` / `any_of` /
  `at_least`; `min_occurrences` solo es válido junto a `at_least` (la sintaxis vieja
  `path = A` + `min_occurrences` ahora da error); `at_least` nombra una sola actividad; `n ≥ 1`.
- **Choice-of-set**: `any_of = A ; B ; C` → `rule = 'any_of'` (separador `;` porque `|`
  ya es precedence).
- `n` viaja dentro del nombre de la regla para **no cambiar la firma** de
  `evaluate_condition`/`evaluate_condition_list` (el LSTM del submódulo las llama).
- Nueva función `case_satisfies_rule(df_case, act_paths, rule)`: evalúa por nombre de
  actividad con la misma semántica que `evaluate_condition`.
- Nota: no sirve `eventually` con A = A para BPIC2012_B (nuestra semántica exige que cada
  ocurrencia tenga otra posterior → siempre falso).

**Bug corregido** en `gan_trainer.py` y `gan_trainer_v2.py` (`_split_timeline_70_10_20`):
la proporción de la regla en train (que se usa como `new_prop_cases`) se calculaba con una
lógica simplificada que trataba todo lo distinto de `required`/`not_allowed` como
coexistence (solo presencia de actividades, sin orden). Ahora usa `case_satisfies_rule`.
Los experimentos previos de RunningExample no se ven afectados (su regla es coexistence /
required, cuya lógica coincide).

**Validación**:
- `validation/test_plantillas_declare.py`: 23 pruebas unitarias (parser y guardas de
  `at_least`, ambas plantillas en las dos funciones, regresión de plantillas existentes,
  arreglo del entrenador) → 23/23 pasan (`python -m pytest validation/test_plantillas_declare.py`).
- `validation/validar_plantillas_vs_cvae.py` + `validation/rules_cvae/*.ini`: aplicado a
  los TEST de CVAE → **100% de coincidencia** con su columna `label` en BPIC2012_A
  (937 casos, 19.32%), BPIC2012_B (937, 26.04%, ya con la sintaxis `at_least`) y Traffic
  Fines (6480, 3.60%).
- Los `rules.ini` existentes del proyecto (RunningExample, PurchasingExample,
  BPI_Challenge_2012, bpic2012_a) se siguen parseando igual.

### 28.4.1 Las 10 reglas soportadas (8 originales + 2 nuevas)

Ejemplos verificados contra el código (A–E actividades genéricas). Tabla descargable con
el mismo contenido: `RULE-GAN_reglas_DECLARE.xlsx` (Descargas del usuario).

| # | Regla | `rules.ini` | Se cumple si… | DECLARE | Cumple / No cumple |
|---|---|---|---|---|---|
| 1 | required | `path = B` | B ocurre | Existence | ⟨A,B,E⟩ / ⟨A,C,E⟩ |
| 2 | not_allowed | `path = ^D` | D no ocurre | Absence | ⟨A,B,C,E⟩ / ⟨A,B,D,E⟩ |
| 3 | directly | `path = A >> C` | A ocurre y al menos una vez C la sigue inmediatamente | ≈ ChainResponse existencial | ⟨A,C,E⟩ / ⟨A,B,C,E⟩ |
| 4 | eventually | `path = A >> * >> E` | A ocurre y cada A va seguida más adelante por E | Response no vacua | ⟨A,B,C,E⟩ / ⟨A,B,E,A⟩ |
| 5 | precedence | `path = B >> \| >> C` | C ocurre y B ocurre antes | Precedence no vacua | ⟨A,B,C,E⟩ / ⟨A,C,B,E⟩ |
| 6 | succession | `path = B >> # >> C` | ambas ocurren, B antes que C y nunca C antes que B | Succession no vacua | ⟨A,B,C,E⟩ / ⟨A,C,B,E⟩ |
| 7 | coexistence | `path = B >> + >> C` | B y C ocurren ambas | ≈ CoExistence | ⟨A,B,C,E⟩ / ⟨A,B,E⟩ |
| 8 | NotChainSuccession | `path = B >> - >> C` | B ocurre y nunca va seguida inmediatamente por C | NotChainSuccession no vacua | ⟨A,B,D,C,E⟩ / ⟨A,B,C,E⟩ |
| 9 | at_least (nueva) | `at_least = B` + `min_occurrences = 2` | B ocurre ≥ 2 veces | Existence(n) / AtLeast | ⟨A,B,C,B,E⟩ / ⟨A,B,C,E⟩ |
| 10 | any_of (nueva) | `any_of = C ; D` | ocurre C o D | Choice (1 de k) | ⟨A,B,D,E⟩ / ⟨A,B,E⟩ |

Diferencias con DECLARE estándar (documentarlas en la subsección *Change specification*):
- **No vacuidad**: eventually, precedence, succession y NotChainSuccession no se cumplen si
  no ocurre su actividad de activación (⟨B,C,E⟩ no cumple eventually(A,E)).
- **coexistence exige ambas**: DECLARE también la da por cumplida si no ocurre ninguna
  (⟨A,E⟩ aquí no cumple).
- **directly es existencial**: basta una A seguida de C (⟨A,C,A,E⟩ cumple aquí; no cumple
  ChainResponse).
- **precedence/succession sobre el grafo de secuencia directa**: con repeticiones
  precedence puede ser más permisiva (⟨C,B,C⟩ cumple precedence(B,C)) y succession más
  estricta (⟨B,C,B,C⟩ no cumple succession(B,C)) que DECLARE.
- **`variation`**: la ruta LSTM la aplica (`+x`, `-x`, `=x` sobre la proporción de train);
  la ruta GAN (`dg_prediction.py`, `call_predict_gan`) la ignora y usa la proporción de
  train → pendiente conectarla si el piloto necesita fijar la proporción de CVAE.

### 28.5 Advertencias de entorno

- Clones: **Documentos** está al día con `origin/gan-module`; **OneDrive está 18 commits
  atrasado** (le faltan, entre otros, los arreglos de CONF/RED). Los archivos de reglas eran
  idénticos en ambos al momento de la verificación.
- En Documentos el **submódulo `GenerativeLSTM` no está inicializado**, pero
  `dg_training.py`, `gan_trainer.py` y `gan_trainer_v2.py` lo importan → antes de entrenar
  desde Documentos: `git submodule update --init GenerativeLSTM`.
- Ambos clones tienen un `CLAUDE.md` sin versionar que es el de GENESIS (Paper 1).
- Existe localmente `data/0.logs/bpic2012_a/` (CSV + `rules.ini` con
  `path = O_DECLINED-COMPLETE`), preparado previamente.

### 28.6 Próximos pasos

1. Inicializar el submódulo en Documentos.
2. Prueba piloto: BPIC2012_A como réplica directa de CVAE (mismo split, condición y
   proporción 16.5%), evaluando con sus scripts; adaptar el formato (un solo timestamp por
   evento → duraciones cero).
3. Implementar la penalización por regla (opción d) para una plantilla.
4. Corregir la Tabla 1 y leer PNC-SYN.

---

## 29. Experimentos de comparación: generación con RULE-GAN, Dynamics y CVAE (2026-11-19)

### 29.1 Decisiones del usuario

- Foco del paper: calidad del comportamiento generado. Dimensiones de evaluación:
  eficiencia, fidelidad, novedad, control condicional, plausibilidad, diversidad.
- Tres escenarios: restrictivo, *enhancing* con *hold-out* (validación de las métricas
  indirectas) y *enhancing* real.
- Logs: BPIC2012 (etiquetas A y B de CVAE), Traffic Fines, PurchasingExample y
  RunningExample. Se descarta ConsultaDataMining. Sepsis queda fuera (su condición es
  temporal).
- Dynamics se usa con su modelo publicado en Zenodo y con la corrección B (29.3).
- Se empieza por RunningExample, con los tres enfoques.

### 29.2 Estructura `experimentos/`

Scripts por enfoque (`dynamics/`, `rule_gan/`, `cvae/`) y lo compartido en `comun/`
(log, división train/test y reglas por log). Modelos, ejecuciones y clones externos no se
versionan. Detalle y comandos en `experimentos/README.md`.

- **Log y división comunes (RunningExample)**: el log de Dynamics es el RE local sin
  `EVENT 1 START`/`EVENT 7 END` (verificado: 540/540 casos idénticos). Su test publicado
  son los últimos 107 casos; train = 433. RULE-GAN y CVAE usan esa misma división.
- **Reglas de RE**: las 6 de Dynamics (`GenerativeLSTM/rules.ini`), con
  `variation = =1`: r1 B>>C (35,9% del log la cumple), r2 ^C (50,9%), r3 C (49,1%),
  r4 A>>*>>D (78,7%), e1 C>>*>>A (0%), e2 A>>C (0%).
- **Reclasificación de PurchasingExample** (verificada con el evaluador del repo): las dos
  reglas que el paper de Dynamics llama restrictivas no las cumple ninguna traza
  (Send RfQ >> Analyze RfQ; Create RfQ >>*>> Create Purchase Requisition) y las dos que
  llama *enhancing* las cumple el 67,9% (Choose best option >> Settle Conditions;
  Settle Conditions >>*>> Create Purchase Order). En los experimentos se clasifican por el
  % del log que las cumple.
- **Submódulo `GenerativeLSTM` inicializado** en Documents (commit fijado 2676747). La
  carpeta previa (205 archivos idénticos al submódulo + `output_files/training_times.csv`,
  restaurado) quedó respaldada fuera del repo en
  `Declarative_final/_respaldo_GenerativeLSTM_20261119`.

### 29.3 Dynamics: error en su generador publicado y corrección B

Con `variation = =1`, `EventLogPredictor.generate_trace` calcula la proporción actual como
`(cumplen + n)/(total + n)` y acepta una traza que cumple solo si esa proporción es menor
que la pedida (1,0). Tras guardar la primera traza vale 1,0 y se rechaza el resto. En
paralelo sale ~1 traza por proceso: 8 trazas en una CPU de 8 núcleos (exactamente el primer
caso de cada uno de los 8 primeros bloques), en vez de las 107 pedidas. Su paquete de
Zenodo muestra lo mismo (4, 3 y 3 casos generados en RE, PE y CDM). El paper afirma que
genera "a comparable number of traces to the original event log".

Corrección B (`experimentos/dynamics/predictor_corregido.py`, sin modificar el submódulo):
solo cambia la regla de aceptación (aceptar mientras falten trazas de cada clase hasta la
meta) y el presupuesto de intentos (10x, igual que RULE-GAN). Resultado en RE: 107 trazas,
107 cumplen, tanto con r1 como con e2 (~50 s por corrida). `--publicado` corre sin corregir.

Otras características de Dynamics que se conservan por ser parte de su método: largo máximo
del modelo de RE (`max_trace_size = 5`) impide trazas de 5 actividades (A B D C E); tras
cumplirse la regla elige la siguiente actividad al azar entre todas (trazas como A B C B);
los tokens `start`/`end` se eliminan después, como en su `hallucinate`.

### 29.4 CVAE: versión del código y entorno

- Los modelos del paper de ICPM 2024 solo cargan con el código anterior a la generación de
  recursos (4ea4553, 17-09-2024). Se usa una copia de trabajo en `c3be4b0`
  (`experimentos/cvae/repo_icpm2024`); esa versión no genera recursos.
- Entorno `cvae` (Python 3.11): `ray` 2.20.0 en vez de 2.24.0 (no existe para Windows con
  Python 3.11) y dependencias indirectas resueltas por pip; `pyarrow` 12.0.1 fijado.
  `bpic2012_a.pkl` referencia `ray.air.checkpoint._CheckpointMetadata`; se carga
  reemplazando solo esa clase de metadatos.
- Prueba: BPIC2012 A, 937 trazas pedidas con la condición, 37.775 eventos, largo medio 40,
  ~24 min por corrida en CPU. 864/937 (92,2%) contienen `O_DECLINED-COMPLETE`.

### 29.5 RULE-GAN

Versión V4 (`GANTrainerV2`, `transformer_wgan`, sin pérdidas auxiliares), con los
hiperparámetros de `dg_training.py`. `experimentos/rule_gan/entrenar.py` reemplaza solo el
split 70/10/20 por la división común. Cadena verificada con un entrenamiento de 2 épocas
(borrado). La regla se impone al generar por muestreo con rechazo (presupuesto 10x); la
penalización por regla (opción d) sigue sin implementarse.

Entrenamiento real en RE (semilla 0, 1.000 épocas, ~0,1 s/época;
`modelos/RunningExample/20261119_185834`). Diferencias con las corridas V4 previas sobre
RE: división común (433/107, sin validación) y log sin `EVENT 1 START`/`EVENT 7 END`.
Generación: r1 → 107 trazas, 107 cumplen; e2 (*enhancing*) → 0 trazas aceptadas de 1.070
intentos.

### 29.6 Métricas de calidad bajo cambio

`evaluacion/metricas_cambio.py` (novedad, novedad no pedida y validada, control condicional,
plausibilidad condicionada a φ por alcance, compatibilidad rol-actividad, fidelidad en lo
que φ no toca, diversidad Damerau-Levenshtein, novedad válida) con 19 pruebas en
`validation/test_metricas_cambio.py` (42/42 pasan junto con las 23 previas).

Limitación verificada: el chequeo de restricciones contradichas por φ es por pares. En RE,
con e1 (C >>*>> A) marca 0 restricciones, pero las 12 trazas candidatas construidas para
cumplir e1 violan al menos 6 restricciones minadas cada una (sobre todo cadenas
START→A y A→B). Pendiente reemplazarlo antes de medir.

### 29.7 Selección del modelo RULE-GAN (2026-11-20)

**Metodología acordada con el usuario.** Se selecciona por log, con la validación (el último
20% cronológico del train) y sin usar el test.
- Búsqueda con hyperopt (TPE), con un presupuesto de 30 configuraciones. Empieza por V4,
  V2, V3, V5 y V6.
- Checkpoints cada 100 épocas. Grilla de temperatura {0,7; 0,85; 1; 1,15; 1,3}. 5 logs
  generados por evaluación.
- Objetivo: el promedio de RED, CTD, 2GD, frecuencias, 1-CONF y la diferencia de
  diversidad, cada una dividida por la de V4.
- Las 3 mejores configuraciones se confirman con 3–5 semillas (Friedman + Holm).
- El λ de la opción (d) se ajusta en la validación. El test se usa una sola vez.
- En los logs grandes se entrena más: hasta 5.000 épocas, con checkpoints cada 500.

Código en `experimentos/rule_gan/{seleccion,buscar_amplia}.py` (antes `buscar.py`).

**Qué es una "época" en `GANTrainerV2`.** Es una iteración: 5 pasos del crítico, cada uno
con medio lote (16 trazas), y 1 paso del generador con 32 trazas. No es una pasada por los
datos.

**Correcciones (2026-11-20).**
- **TPE repetía configuraciones.** En RE, 9 de los 30 ensayos fueron configuraciones ya
  entrenadas, con resultado idéntico (misma semilla); quedaron 21 distintas. En PE, 1 de
  los primeros 19. Ahora `buscar_amplia.py` reutiliza el resultado sin volver a entrenar, y el
  presupuesto cuenta configuraciones distintas.
- **NaN con duraciones constantes.** En BPIC2012 y Traffic Fines la duración es siempre 0
  (un solo timestamp por evento). La normalización lognorm de `FeaturesMannager` queda en
  0/0 = NaN, y el entrenamiento se rompía. `entrenar.py` deja esa variable en 0 sin
  modificar el entrenador; el predictor ya trataba el caso max = min. En RE y PE no cambia
  nada.

**Costo medido en BPIC2012.** Medido en CPU (i5-10300H), sin otros procesos, con 101
iteraciones y la división común.

| Versión | Largo máximo 175 | Largo máximo 100 |
|---|---|---|
| V2 | 1,76 s/iteración | 0,65 s/iteración |
| V4 | 6,56 s/iteración | 2,27 s/iteración |

- **Costos fijos.** La preparación tarda 33–41 s y la compilación 11–24 s. En RE, V4
  tarda ~0,1 s/iteración.
- **Largo de las trazas.** BPIC2012 tiene 4.684 casos. El largo medio es 39,9, el
  percentil 99 es 106 y el máximo 175 (en la validación, 133). 57 casos (1,2%) superan
  los 100 eventos; truncar a 100 quita 1.262 eventos (0,7%).
- **Costo de evaluar un log generado de 468 trazas.**
  - Generación: 6,4 s.
  - RED 0,9 s, 2GD 0,4 s, CONF 0,25 s; CTD y frecuencias son despreciables.
  - Diversidad: 33,7 s con 20.000 pares y 3,4 s con 2.000.
  - En la validación, la diversidad con 2.000 pares (5 semillas) da 0,553–0,561, contra
    0,554 con 20.000.
- **MINERful sobre el subtrain** (para CONF): 15 s, 199 restricciones.

**Resultado de la búsqueda en RE y PE (Fase 1, semilla 0, 30 configuraciones distintas
por log).** Objetivo: menor es mejor; V4 vale 1 en su última época con T = 1. Archivos:
`experimentos/rule_gan/busqueda/<log>/seleccion/ensayos.csv`.

| Log | Propuestas de TPE | 1.ª | 2.ª | 3.ª | V4 |
|---|---|---|---|---|---|
| RE | 48 | **V4** (64/4/3/256/16): 0,846, época 801, T 0,7 | 64/4/2/64/16, bg 5: 0,905 | 64/4/2/256/8, bg 5: 0,943 | 0,846 (1.º) |
| PE | 51 | **64/2/3/128/16**, sin pérdidas auxiliares: 0,875, época 601, T 0,7 | 64/2/3/256/16: 0,902, T 1,0 | 32/2/2/128/8, bg 5: 0,911 | 0,984 |

Notación de las configuraciones: d_model/heads/blocks/ff/time2vec.

- **Temperatura elegida:** en RE fue 0,7 (el mínimo de la grilla) en 28 de 30
  configuraciones. En PE: 0,7 en 18, 0,85 en 6, 1,0 en 3, 1,3 en 2 y 1,15 en 1.
- **Los tiempos de PE no sirven como medida de costo** (`seg_total` en `ensayos.csv`).
  Según el registro de eventos de Windows, el equipo se suspendió unos 30 min de cada
  hora, también enchufado, y de corrido entre las 02:10 y las 05:12. El tiempo medido
  incluye esas suspensiones.
- La medición de BPIC2012 (19:53–20:18) corrió enchufada y sin suspensiones.

**Piloto en BPIC2012 (2026-11-21).** V4, log truncado a 100 eventos por caso,
5.000 iteraciones con semilla 0. Cada checkpoint (cada 500) se evaluó contra la validación
completa con T = 1 y 5 logs generados, y la diversidad con 2.000 pares.

- **Entrenar más no mejora.** Normalizado por la iteración 5.000, el objetivo vale 0,83
  (501), 2,31 (1001), 1,00 (1501), 0,87 (2001), 0,82 (2501), 0,84 (3001), 1,28 (3501),
  0,92 (4001), 1,00 (4501) y 1,00 (5000). Las diferencias entre checkpoints superan las
  diferencias entre los 5 logs de un mismo checkpoint (CV mediano: 2GD 0,2%, CTD 10%).
- **Bajar la temperatura no mejora.** En la iteración 501, el 2GD vale 0,837 con T = 0,1
  y 0,828 con T = 1. En la 2501, vale 0,883 con T = 0,1 y 0,848 con T = 1.
- **Distancia al log real.**

  | Comparación | 2GD | CTD | 1-CONF |
  |---|---|---|---|
  | Real contra real (3 muestras de 468 trazas del subtrain contra la validación) | 0,045 | 1,1·10⁵ s, 1,3 días | 0,037 |
  | RULE-GAN, mejores checkpoints | 0,82–0,85 | 1,6–2,5·10⁶ s, 18–29 días | 0,38–0,48 |

  El ciclo medio de la validación es 19,2 días.
- **Trazas generadas (iteración 2501, T = 1).** Largo medio 68,6, contra 40,1 en la
  validación. Pares consecutivos de la misma actividad: 20,8%, contra 0,3%. El 77%
  empieza con `A_SUBMITTED-COMPLETE`; en la validación, el 100%. Los primeros eventos
  siguen el patrón real y después se degradan.
- **Los empates de timestamp no lo explican.** El 7,4% de los pares de eventos
  consecutivos comparte timestamp, pero reordenarlos como lo hace 2GD cambia el 2GD de la
  validación en 0,003.
- **Referencia CVAE** (modelo publicado, 937 trazas *deviant*, comparadas contra las 81
  *deviant* de la validación): 2GD 0,12, CTD 2,6 días, 0,7% de pares repetidos, largo
  41,6. Real contra real con el mismo subconjunto: 2GD 0,088.
- **Costo.** Duración de reloj: 15,8 h, por suspensiones y tiempo en batería. Según
  Windows, el equipo pasó a batería a la 01:48 y se suspendió repetidamente.

### 29.8 Espacio reducido de hiperparámetros de RULE-GAN (2026-11-27)

**Decisiones del usuario.**
- La configuración de RULE-GAN se elige **por log**, como en Dynamics.
- La tasa de aprendizaje entra en la búsqueda. Las betas de Adam quedan fijas.
- El espacio se reduce a una **grilla de 12 configuraciones** que se prueban todas, en
  cada log.

**Cómo eligen la arquitectura otros trabajos** (verificado en los papers).
- **Arquitectura fija para todos los logs:** Tax et al. 2017, ProcessTransformer (solo
  explora el lote y las cabezas en validación), CVAE y ProcessGAN.
- **Familia fija con ajuste por log:**
  - Camargo et al. 2019: búsqueda aleatoria, unos 220 modelos por log.
  - DeepSimulator: grilla de 48 configuraciones.
  - CoSMo: grilla.
  - Teinemaa et al. 2019: TPE por dataset.
  - Dynamics: 10 ensayos de hyperopt por log, elegidos con val_loss.
- **Dynamics por dentro:** su paper describe una sola arquitectura, pero sus modelos de
  Zenodo difieren por log.
  - RE y PE: shared_cat, n-grama 5, 100 neuronas.
  - CDM: concatenated, n-grama 10, 50 neuronas.
  - Sus archivos `OP_*.csv` tienen 10 ensayos por log.
- **Tasa de aprendizaje en GANs:**
  - Lucic et al. 2018 la buscan por dataset, y dicen que los valores óptimos *"are
    different for each data set"*.
  - Encontraron que β₁ *"does not seem to significantly impact any algorithm"*.

**Tiempo de entrenamiento medido en el mismo equipo** (2026-11-27, enchufado). Dynamics
corrió con su `ModelTrainer` sin modificar, la configuración publicada y 200 épocas con
*early stopping*. RULE-GAN es V4 (1.000 iteraciones más la evaluación).

| | RE | PE |
|---|---|---|
| Dynamics, una configuración | ~3 min (200 épocas) | ~5 min (paró en la época 96) |
| RULE-GAN V4, una configuración | ~3 min (2,2 de entrenamiento + 0,7 de evaluación) | ~16 min (11,5 + 4,5) |

Los papers revisados no reportan tiempos de entrenamiento.

**Evidencia de la búsqueda amplia** (29.7; mediana del objetivo por valor, 30
configuraciones por log):

| Hiperparámetro | RE | PE | En la grilla |
|---|---|---|---|
| d_model | 64: 1,00; 32: 1,17 | 64: 0,97; 32: 1,05 | 64 fijo |
| time2vec_dim | 16: 1,02; 8: 1,18 | 16: 0,97; 8: 1,03 | 16 fijo |
| Bloques | 3: 1,00; 2: 1,06 | 3: 0,99; 2: 0,99 | 3 fijo |
| ct_lambda | 0: 1,00; 0,1: 1,01; 1: 1,16 | 0: 0,98; 0,1: 0,99; 1: 1,11 | 0 fijo |
| bg_lambda | 0: 1,02; 0,05: 1,05; 5: 1,01 (mejor configuración con 0) | 0: 0,97; 0,05: 1,02; 5: 1,07 | 0 fijo |
| ff_dim | 64: 1,20; 128: 1,05; 256: 0,99 | 64: 1,12; 128: 0,98; 256: 0,98 | {128, 256} |
| Cabezas | 4: 1,03; 2: 1,06 (ganadora con 4) | 2: 0,98; 4: 1,03 (ganadora con 2) | {2, 4} |

Las ganadoras de la fase 1a (V4 en RE y 64/2/3/128/16 en PE) están en la grilla.

**Grilla** (`experimentos/rule_gan/buscar_grilla.py`):
- **Variables:**
  - cabezas {2, 4};
  - ff_dim {128, 256};
  - tasas (crítico, generador) {(1e-4, 2e-4), (1e-4, 1e-4), (4e-4, 1e-4)}.
- **Fijos:**
  - d_model 64, 3 bloques, time2vec 16, bg_lambda = ct_lambda = 0;
  - betas (0; 0,9), dropout 0,1, latente 64, lote 32, 5 pasos del crítico, λ del
    gradient penalty 10, lognorm;
  - 1.000 iteraciones con checkpoints cada 100.
- **Temperaturas:** se agregan 0,5 y 0,6, porque en RE se eligió 0,7 (el mínimo de
  entonces) en 28 de 30 configuraciones.
- **V4 va primero**, porque fija la referencia del objetivo.
- **Reutilización:** en RE y PE se reutilizan las 3 configuraciones ya evaluadas en la
  fase 1a (misma referencia de V4 y mismo modelo DECLARE); solo se evalúan las
  temperaturas 0,5 y 0,6. Quedan 9 configuraciones por entrenar en cada uno; en BPIC2012,
  las 12.
- **Implementación:** `GANTrainerV2` acepta `lr_d`, `lr_g`, `beta_1` y `beta_2`, con los
  valores de V2–V6 por defecto, y los guarda en `model_parameters.json`. Verificado con
  un entrenamiento de 2 iteraciones.

### 29.9 Estado del arte: generadores con cambios *enhancing* y cómo miden la calidad (2026-11-27)

Pedido del usuario: confirmar la problemática con una búsqueda amplia.
- **Cómo se buscó:** búsquedas web por familias de palabras clave (what-if con deep
  learning, generación condicionada/controlable, conocimiento a priori en PPM,
  counterfactuals, LLMs, difusión, data augmentation, simulación con agentes, revisiones
  sistemáticas), y lectura de las secciones experimentales.
- **Complementa** lo ya revisado en §26–27 (Fast Synthetic, ProcessGAN, PURPLE, CVAE,
  PosLan, DeepSimulator, CoSMo, Dynamics, Singh et al.).

**Generadores aprendidos y condicionados por el usuario**

| Trabajo | Condición | ¿Comportamiento ausente del log? | Calidad medida |
|---|---|---|---|
| Dynamics (Barón-Espitia et al. 2024) | Reglas Declare del usuario | **Sí** (restrictive y enhancing) | Contra un modelo what-if editado a mano, no contra el log base; enhancing no validado en un log real (§27.2) |
| CoSMo (Oyamada et al. 2024) | Vector de reglas descubiertas, invertidas | No: solo reglas ya descubiertas (§27.4.7) | Cumplimiento de reglas, MAE del tiempo restante |
| CVAE (Graziosi et al. 2024; extensión en Process Science 2025) | Etiqueta calculada del log | No | RED, CTD, 2GD, CONF (sobre variantes nuevas), tasa condicional |
| Neuro-Symbolic PPM (Mezini, Umili, Donadello, Maggi, Mancanelli, Patrizi; arXiv 2509.00834, Information Systems 2026) | LTLf integrada en el entrenamiento de un predictor de sufijos | No: restricciones minadas del test con Declare Miner | % de satisfacción de LTLf y similitud DL contra el sufijo real |
| Di Francescomarino et al. (BPM 2017) | LTL a priori en el beam search de un LSTM | No: conocimiento que se cumple en el futuro real | Exactitud contra el sufijo real |

**Generadores aprendidos sin condición del usuario.**
- **ProcessGAN.**
- **AVATAR** (Theis y Darabi, IEEE Access 2020). Usa una SGAN para aproximar las
  variantes no observadas de un sistema. Evalúa con 15 sistemas *ground truth*
  sintéticos: divide las variantes en 70% observadas y 30% no observadas y mide cuántas
  no observadas recupera.
- **PALSYN** (Process Science 2025, privacidad diferencial).
- **Generadores con privacidad diferencial basados en difusión** (arXiv 2504.06418).
- **Comparación de técnicas de augmentation** (Padella, Vinci, de Leoni, arXiv
  2511.01896). Siete técnicas: DSIM, LSTM, LSTM-GAN, RIMS, SIMOD, AgentSimulator y CVAE;
  en CVAE excluyen el condicionamiento. Miden:
  - similitud con el log real: CFLD, n-gramas, AED, RED, CED, CTD, CAR, CWD, RBCED, HWD y
    DAD;
  - utilidad (entrenar con el sintético y probar con el real);
  - entropía y tiempo.

  No evalúan aparte las trazas nuevas.
- **SiamSA-PPM** (van Straten, Padella, Hassani; arXiv 2610.24777). Augmentation
  estadística que inyecta variantes no observadas. Se evalúa con entropía, exactitud y
  distribuciones en las bifurcaciones XOR. Reconoce que *"A potential concern with event
  log augmentation is the validity of the generated traces"* (cita tomada de un resumen,
  no verificada textualmente).
- **Augmentation con LLMs** (Käppel et al., Information Systems 2026). Agrega
  comportamiento plausible que falta en el log, no especificado por el usuario; según la
  nota de FAU se evalúa por exactitud de predicción. Texto completo no leído.

**Counterfactuals para explicar predictores.** Son búsquedas (algoritmos genéticos o
evolutivos), no generadores aprendidos de logs, y producen trazas individuales, no logs.
- **CREATED** (Hundogan et al., CAiSE 2023).
  - Puede generar secuencias ausentes del log, pero no acepta restricciones del usuario.
  - La viabilidad suma cuatro términos: factibilidad (verosimilitud de un modelo de Markov
    entrenado con el log), cambio en el resultado, esparsidad y similitud DL.
- **Buliga, Di Francescomarino, Ghidini, Montali, Ronzani** (arXiv 2503.01792, 2025).
  - Algoritmo genético guiado por autómatas de LTLp.
  - Mide distancia, esparsidad, diversidad e *implausibility*; esta última es la
    distancia a la traza de entrenamiento más cercana.
- **También en esta línea:** DiCE4EL, LORELEY y Buliga et al. (arXiv 2403.11642, con
  restricciones Declare).

**Simulación con cambios por edición de un modelo** (sin generador aprendido condicionado):
- Simod y DeepSimulator.
- AgentSimulator (Kirchdorfer et al., ICPM 2024): el what-if queda como extensión
  planeada.
- Rediseño con LLMs (arXiv 2611.19623, DH-BPR): el LLM propone y la simulación evalúa.
- Özdemir, Kirchdorfer et al. (arXiv 2505.22316, 2025): la evaluación estándar compara
  contra un log de test, y *"does not adequately distinguish between the intrinsic
  quality of the BPS model and the complexity introduced by concept drift"*. Proponen un
  marco de utilidad, que en sus experimentos usa un modelo *ground truth* sintético.

**Resultado de la búsqueda.** No se encontró ningún generador aprendido y condicionado,
aparte de Dynamics, que permita especificar comportamiento ausente del log. Dynamics no
mide la calidad del log generado frente al log base. Las medidas de calidad de
comportamiento nuevo que existen están en áreas vecinas:
- en counterfactuals, la plausibilidad se mide como cercanía a los datos observados;
- en AVATAR, la validez se mide contra un sistema *ground truth* sintético.

**Pendiente (no accesible sin login de Springer o con error 403).**
- Revisión sistemática de Kuhn, Zisgen, Grüger, Maldonado, Koschmider, Bergmann,
  *"A systematic review of synthetic event data generation"* (Process Science, 2026,
  10.1007/s44311-026-00060-w).
- Extensión de CVAE en Process Science (10.1007/s44311-025-00017-5).
- Casciani et al. 2026.
- Texto completo de Käppel et al. 2026.

**Revisión sistemática leída (2026-11-27)**: Kuhn, Zisgen, Grüger, Maldonado, Koschmider,
Bergmann, *"A systematic review of synthetic event data generation: overview, challenges,
and research directions"*, Process Science 3:26 (2026), 10.1007/s44311-026-00060-w. PDF
compartido por el usuario.

**Alcance de la revisión.**
- 52 estudios revisados por pares, hasta el 30-01-2026.
- La consulta exige la palabra "synthetic", y excluye preprints, tesis y literatura gris.
- **Dynamics no está incluido** (no aparece en las referencias).

**Objetivo what-if: 8 estudios** (Tabla 4).
- Los estudios: Camargo 2023 (DeepSimulator); Burattin 2026 (PURPLE); Buliga 2025
  (WISDOM); Friederich 2026 (PySPN); Graziosi 2024 (CVAE); Kuhn 2024 (Data Petri nets con
  programación probabilística); Lay 2022; Oyamada 2024 (CoSMo).
- Por enfoque (Fig. 6): 2 basados en datos, 3 basados en conocimiento y 3 híbridos.
- p. 16: *"These generators are primarily based on KD and hybrid approaches"*.
- p. 5, citando a Camargo 2023: la baja interpretabilidad de los modelos basados en
  datos *"can restrict their suitability for applications such as what-if analysis"*.

**Evaluación.**
- La revisión la clasifica en semejanza, utilidad y privacidad.
- p. 32: *"the field largely assesses synthetic logs through statistical similarity to the
  real log and through their use in downstream tasks"*.
- p. 32: la evaluación *"is frequently treated as a generic checklist to be executed
  rather than being derived from the intended use case"*.

**Desafíos que plantea.**
- **C4** (p. 35): *"A key challenge is to align evaluation criteria and metrics with the
  stated purpose of generation, ensuring that benchmarking, sharing, augmentation, and
  what-if analysis are validated with purpose-specific quality notions rather than
  generic similarity measures."*
- **C14:** faltan marcos estándar de evaluación.
- **C15:** corrección y cobertura del comportamiento generado.
- **C8:** técnicas de síntesis condicional. Ojo: ahí *"Enhancing"* significa "mejorar";
  no es el *enhancing change* de Dynamics.
- **Control-flow** (p. 27): *"handling long and highly variable traces without degrading
  realism or utility"*, y *"validity and constraint satisfaction"*.

**Trabajo nuevo, pendiente de leer: WISDOM** (Buliga, Meneghello, Graziosi, Ronzani,
ICPM 2025, 10.1109/ICPM66919.2025.11220730).
- Según su resumen (nota de FBK): generadores basados en datos proponen escenarios
  what-if y una simulación los valida y refina.
- Según la revisión: usa VAEs, y *"DECLARE constraint conformance to ensure that
  'what-if' scenarios remain logically feasible"* (p. 26).
- No se ha verificado cómo se especifican los escenarios: si con etiquetas del log, como
  CVAE, o con comportamiento ausente del log. El texto completo está en IEEE Xplore, que
  requiere acceso.

**Citas utilizables de Kuhn et al. 2026 para el paper** (lista acordada con el usuario,
2026-11-27; páginas del PDF de Process Science 3:26).

- **Introducción y motivación:**
  - p. 4: *"synthetic data aims to enable what-if analyses via causal modeling, allowing
    exploration of alternative distributions or interventions without being locked into
    historical data assumptions"*.
  - p. 2: *"conducting what-if analyses under controlled conditions"*.
  - p. 30: *"increasingly also for what-if analysis"*.
  - p. 36: *"evaluation practices have not kept pace"*.
  - p. 36: *"stronger, purpose-driven validation"*.
- **Problemática y gap:**
  - p. 32: *"the field largely assesses synthetic logs through statistical similarity to
    the real log and through their use in downstream tasks"*.
  - p. 35, C4: *"what-if analysis are validated with purpose-specific quality notions
    rather than generic similarity measures"*.
  - p. 32: *"evaluation is frequently treated as a generic checklist [...] it remains
    unclear under which conditions a generator is trustworthy for its stated purpose"*.
  - p. 5: *"limitations may propagate into the generated data"*.
  - C14 (marcos estándar de evaluación) y C15 (corrección y cobertura).
- **Related Work y posicionamiento:**
  - Taxonomía conocimiento / datos / híbrido. Un híbrido es *"injecting domain constraints
    into learning-based generators"* (p. 5): RULE-GAN se clasifica como híbrido, deep
    learning, GAN.
  - What-if *"primarily based on KD and hybrid approaches"* (p. 16); 8 de 52 estudios.
  - p. 5 (citando a Camargo 2023): la baja interpretabilidad de los generadores basados en
    datos limita su uso en what-if.
  - C2 (p. 33): integrar restricciones en la síntesis aprendida.
- **Metodología de evaluación:**
  - Semejanza = fidelidad; utilidad = adecuación al propósito; privacidad = fuera de
    alcance.
  - La eficiencia computacional se clasifica como utilidad (p. 25).
  - *"structured scenario-based evaluation to test specific constraints and use cases"*
    (p. 29): respalda los 3 escenarios.
  - C8: control condicional.
  - p. 27: validez y satisfacción de restricciones.
  - C10: compatibilidad rol-actividad.
- **Discusión y limitaciones:**
  - p. 27 y C7: trazas largas (hallazgo de BPIC2012).
  - C18 y p. 30: sensibilidad a hiperparámetros e *"unstable training behavior"*.
  - C1 y C6: validación con expertos (limitación declarada).
- **Cuidados:**
  - La revisión no distingue restrictive de enhancing.
  - No incluye a Dynamics.
  - En C8, *"Enhancing"* significa "mejorar".

**Extensión de CVAE leída (2026-11-27)**: Graziosi, Ronzani, Buliga, Di Francescomarino,
Folino, Ghidini, Meneghello, Pontieri, *"Generating multiperspective process traces using
conditional variational autoencoders"*, Process Science 2:8 (2025),
10.1007/s44311-025-00017-5. PDF compartido por el usuario.

- **La condición debe existir en el log** (p. 12): *"it must be present in the log (or
  must be deterministically obtained from it) in order to be used by the model during
  training"*. Por construcción, CVAE solo puede condicionar sobre comportamiento observado.
- **Su ejemplo motivador** (p. 6) es un *concept drift* con un tratamiento nuevo. Se
  entrena con todo el log, incluidas trazas posteriores al drift (`c = True`), así que el
  comportamiento "nuevo" está en los datos.
- **Qué evalúan** (p. 19–20): un subconjunto del marco de Chapela-Campa et al. 2025.
  - Métricas: CFLD, 2GD, RED, CTD y CWD.
  - *"All metrics are computed by comparing the generated log with the test log"*.
  - CONF: restricciones Declare minadas del log completo con soporte 90%, solo sobre
    variantes generadas que no están en train.
  - Análisis de variantes en train y test.
  - Tasa condicional real (el objetivo es reproducir la tasa de train; desviación de hasta
    7%).
  - Línea base real contra real (`train_log`).
- **Citas útiles para nuestra problemática:**
  - p. 2: *"existing DL-based generative models are rigid, limiting the generation of
    distributions different from the training data"*.
  - p. 2, sobre los modelos híbridos: *"While they may have potential to generate specific
    data for dimensions of interest, an assessment of this capability is still missing"*.
  - p. 3: *"unlike many simulation scenarios that aim to closely replicate historical
    data, generative models in a conditional context should introduce variability in the
    generated output while remaining within process constraints"*.
  - p. 9: *"no single architecture consistently outperforms others across different
    datasets"* (citando a Ketykó 2022). Respalda la selección por log.
  - p. 9: las GANs son *"prone to challenges such as mode collapse"*.
- **Configuración:**
  - Decodificación argmax (p. 16).
  - Hiperparámetros fijos para todos los datasets (Tabla 3; LSTM de 200, latente 10).
  - División 60/20/20 con early stopping de paciencia 500.
  - 10 logs generados por evaluación.
  - En BPIC2012 se concatena el lifecycle a la actividad.
- **ProcessGAN en BPIC2012** (Tabla 6): CONF de 48,8–68,3% (CVAE 97,3%, LSTM 98,4–98,7%)
  y cobertura de variantes 0 (Tabla 5). Es comparable a nuestro piloto V4 (1-CONF
  0,38–0,48), aunque la definición de CONF difiere.
- **Limitación declarada:** solo variables condicionales binarias.

**Resumen de WISDOM** (compartido por el usuario; el texto completo sigue pendiente):
- Problema que aborda: los generadores producen trazas de forma independiente y no
  capturan *"concurrency, resource contention, and workload distribution"*.
- Propuesta: generadores basados en datos proponen escenarios what-if; la simulación (BPS)
  los *"validated and refined [...] to ensure consistency and feasibility at the log
  level"*.
- Evaluación: *"an established evaluation framework"* (no nombrado en el resumen).
- Resultado: *"generative methods fail to capture the full intricacies of process
  behaviour"*.
- El resumen no indica cómo se especifican los escenarios ni si admiten comportamiento
  ausente del log.

### 29.10 Resultados de la grilla reducida en RE y PE (2026-11-27)

Una semilla (0), 12 configuraciones por log, 9 entrenadas y 3 reutilizadas de la fase 1a.
Duración: RE unos 25 min y PE unas 2,5 h, seguidas, con el equipo enchufado. Resultados
en `experimentos/rule_gan/busqueda/<log>/grilla/`.

**Ganadora por log** (objetivo: menor es mejor, 1 = V4 de la fase 1a):

| Log | Ganadora | Cabezas | ff_dim | Tasas (crítico, generador) | Época | T | Objetivo | 2.ª |
|---|---|---|---|---|---|---|---|---|
| RE | V4 | 4 | 256 | (1e-4, 2e-4) | 801 | 0,5 | 0,825 | G12 (4, 256, 4e-4/1e-4): 0,884 |
| PE | G09 | 4 | 128 | (1e-4, 1e-4) | 801 | 0,5 | 0,858 | G02 (2, 128, 1e-4/2e-4): 0,869 |

En PE, V4 quedó última (0,981). En la fase 1a las ganadoras eran V4 en RE (0,846) y
G02 en PE (0,875); con las temperaturas 0,5 y 0,6 bajan a 0,825 y 0,869.

**Métricas de las ganadoras, divididas por las de V4 de referencia:**

| Log | Config. | RED | CTD | 2GD | freq_act | 1-CONF | div_gap |
|---|---|---|---|---|---|---|---|
| RE | V4 | 0,35 | 0,98 | 0,91 | 0,71 | 1,03 | 0,97 |
| PE | G09 | 0,57 | 0,69 | 1,05 | 1,04 | 1,02 | 0,78 |
| PE | G02 | 0,69 | 0,62 | 1,06 | 0,96 | 0,99 | 0,88 |

Ninguna configuración generó trazas vacías.

**Mejor tasa para cada par (cabezas, ff_dim):**

| Cabezas, ff_dim | RE | PE |
|---|---|---|
| 2, 128 | actual (1e-4, 2e-4) | actual |
| 2, 256 | crítico más rápido (4e-4, 1e-4) | actual |
| 4, 128 | actual | iguales (1e-4, 1e-4) |
| 4, 256 | actual | crítico más rápido |

La tasa actual gana en 5 de 8 pares, el crítico más rápido en 2 y las iguales en 1, que
es la ganadora de PE.

**Temperatura elegida:**
- RE: 0,5 en 10 de 12 configuraciones (0,6 y 0,7 en una cada una).
- PE: 0,5 y 0,6 en 4 cada una; 0,7 en 2; 0,85 y 1,0 en una.
- Las dos ganadoras quedaron en 0,5, el mínimo de la grilla.

### 29.11 Primera comparación: RunningExample con r1, escenario restrictivo (2026-11-27)

**Decisiones del usuario.**
- Log RunningExample y regla r1 (Task B >> Task C), con los eventos ordenados por
  inicio.
- CVAE entra en dos filas: su método (genera con la etiqueta y no verifica la regla) y
  con el mismo rechazo que Dynamics y RULE-GAN.

**Hallazgo: el soporte de r1 depende del orden de los eventos.** En RE, C y D empiezan
en el mismo instante en los 150 casos que tienen las dos. Con r1, en el log completo:

| Orden de los eventos | Casos que cumplen r1 | Qué variantes cuentan |
|---|---|---|
| Por inicio, empates en el orden del log (`evaluate_condition_list`) | 115 de 540 (21,3%) | Solo A-B-C-E |
| Por fin | 194 (35,9%) | A-B-C-E y 79 de los A-B-?-?-E |
| Orden parcial por rango de inicio (`case_satisfies_rule`, `evaluate_condition`) | 265 (49,1%) | Todas las que tienen C |

- El 35,9% que figuraba en 29.2 y en el `.ini` sale de ordenar por fin. Ya se corrigió el
  comentario del `.ini`.
- r2, r3 y r4 dan lo mismo con cualquier orden.
- En las trazas generadas no hay empates de inicio, así que las dos funciones coinciden
  y el problema afecta solo a las referencias reales.
- Con orden por inicio: train 99 de 433 casos, subtrain 78 de 346, validación 21 de 87,
  test 16 de 107.
- **Pendiente para el hold-out:** `rule_gan/entrenar.py --excluir-regla` usa
  `case_satisfies_rule`. Con r1 sacaría las 219 trazas de train con C, en vez de las 99
  A-B-C-E.

**Configuración** (5 corridas por enfoque, semillas 0 a 4, 107 trazas por corrida = casos
de test; presupuesto de 10x en los que rechazan):
- **Dynamics:** su modelo publicado con la corrección B. Ahora `predictor_corregido.py`
  anota cada traza generada para contar intentos.
- **RULE-GAN:**
  - V4, la ganadora de la grilla en RE, reentrenada con el train completo (433 casos,
    801 iteraciones, 93 s).
  - `generar.py` ya no usa `GANPredictor`: genera con el checkpoint y la temperatura de
    la selección (801, T = 0,5), con la misma decodificación que `seleccion.generar_libre`.
  - Acepta la traza si cumple r1, evaluada con `cumple_regla`.
- **CVAE:**
  - `cvae/entrenar.py` entrena con su código (c3be4b0), su procedimiento
    (`run_pipeline.py`) y sus hiperparámetros del paper.
  - Datos: TRAIN = subtrain, VAL = validación; etiqueta `deviant` si cumple r1.
  - Un solo timestamp por evento: el de inicio.
  - Early stopping en la época 1.442 y checkpoint elegido 1.350, con su criterio de menor
    `loss` de entrenamiento con w_kl = 1. Duró 645 s.
  - `loss` de entrenamiento 8,5 contra 64,7 de validación.
  - `generar_regla.py` genera sin rechazo y con rechazo.

**Resultados** (`experimentos/resultados/RunningExample/r1_directly_TaskB_TaskC/`, media
de 5 corridas). La fidelidad se mide contra las 16 trazas de test que cumplen r1 (todas
A-B-C-E).

| Dimensión | Métrica | Train filtrado | Dynamics | RULE-GAN | CVAE | CVAE + rechazo |
|---|---|---|---|---|---|---|
| Eficiencia | Entrenamiento (s) | | (publicado) | 92,8 | 645 (por regla) | 645 (por regla) |
| | Generación (s) | | 72,5 | 0,9 | 1,6 | 2,9 |
| | Intentos por traza | | 1,07 | 3,62 | 1,00 | 1,01 |
| Fidelidad | RED | 0,014 | 0,063 | 0,130 | 0,102 | 0,102 |
| | CTD (h) | 0,69 | 1,16 | 1,14 | 1,30 | 1,28 |
| | 2GD | 0 | 0,284 | 0,153 | 0,005 | 0,003 |
| | freq_act | 0 | 0,214 | 0,036 | 0,002 | 0,002 |
| Novedad | Trazas nuevas | 0 | 0,865 | 0,544 | 0,017 | 0,011 |
| | Novedad no pedida | 0 | 0,865 | 0,310 | 0,004 | 0,004 |
| Control | Cumplen r1 | 1 | 1 | 1 | 0,994 | 1 |
| Plausibilidad | CONF | 1 | 0,535 | 0,878 | 0,999 | 0,999 |
| | Estricta | 1 | 0,135 | 0,662 | 0,996 | 0,996 |
| | Rol-actividad | 1 | 0,731 | 0,910 | (sin roles) | (sin roles) |
| Diversidad | Damerau-Levenshtein (referencia: 0) | 0 | 0,205 | 0,151 | 0,007 | 0,005 |

**Variantes generadas** (535 trazas por enfoque):
- **Dynamics:** A-B-C 28%; A-B-C seguida de B, D, C o A, 12–16% cada una; A-B-C-E (la
  real) 13,5%. Al cumplirse la regla, elige la siguiente actividad al azar (29.3).
- **RULE-GAN:** A-B-C-E 45,6%. En el 54% de las trazas sigue una actividad después de
  E (B 15,7%, D 13,1%, E 10,1%, A 7,9%, C 4,7%), y A-B-C-C-E aparece en el 2,8%.
- **CVAE:** A-B-C-E 98,3%. El 1,7% restante: A-B-C-C-E, A-B-E, A-B-C y A-B-C-E-E.
  Además, CVAE informa que puso en 0 el 13–15% de sus tiempos, que salían negativos.

**Limitaciones de la medición:**
- **El modelo DECLARE es permisivo en RE.** Tiene 13 restricciones (soporte ≥ 0,9), todas
  sobre A, B y E, y no hay "E al final" ni "C una vez". Por eso A-B-C-E-D, A-B-C-E-C y
  A-B-C-C-E no violan nada, y la novedad válida de RULE-GAN (0,206) cuenta trazas
  implausibles.
- **La referencia de fidelidad es chica:** 16 trazas de una sola variante.
- **CVAE no genera duraciones** (inicio = fin), lo que afecta RED y CTD.
- **El entrenamiento de Dynamics no se midió**, porque se usa su modelo publicado.
- **CVAE se entrena una vez por regla**; RULE-GAN y Dynamics, una vez por log.
- **El tiempo de CVAE incluye el costo de ray tune**: un reporte por época y un
  checkpoint cada 50.

### 29.12 Revisión de las métricas y de la configuración de los generadores (2026-11-27)

**Métricas comparadas con `log_distance_measures` 2.0.0** (Chapela-Campa et al.; es la
que usa CVAE en `evaluation/compute_log_distance_measure.py`):

| Métrica | Nuestra implementación | Referencia | Efecto en RE con r1 |
|---|---|---|---|
| RED | Posición relativa de cada inicio dentro del ciclo, en [0, 1]; no cambia si se escalan los tiempos | Horas desde el inicio del caso de cada inicio de evento (en bins de 1 h), con Wasserstein | Cambia el orden entre Dynamics y CVAE: nuestra 0,063 y 0,102; la de referencia 0,500 y 0,458 |
| CTD | Wasserstein continuo sobre max(fin) − min(inicio), en segundos | Lo mismo, con bins de 1 h | Mismo orden (nuestra 1,16 / 1,14 / 1,30 h; referencia 1,00 / 1,02 / 1,29) |
| 2GD | Distancia de variación total entre distribuciones de bigramas, sin marcas de inicio ni fin | Bigramas con relleno de inicio y fin; diferencias de frecuencias absolutas / (total 1 + total 2) | Con logs de distinto tamaño la de referencia mide el tamaño: con la misma distribución, 99 contra 16 trazas da 0,722. Con relleno y frecuencias normalizadas: Dynamics 0,343, RULE-GAN 0,173, CVAE 0,004 (sin relleno: 0,284, 0,153, 0,005) |

- **Casos conocidos (correctos):**
  - 2GD: logs idénticos 0; AB-BC contra AB-BD 0,5; misma distribución con distinto
    tamaño 0.
  - CTD: ciclos de 180 contra 240 s dan 60.
  - Damerau-Levenshtein: AB contra BA da 0,5.
  - Novedad: 0,5 y 0,5 en un caso armado.
- **Sin relleno, 2GD no ve dónde termina la traza:** A-B-C contra A-B da 0,5, por el
  bigrama que falta, y no detecta el fin distinto.
- **CONF de CVAE** (Declare4Py: DeclareMiner con soporte 0,9 y cardinalidad 2;
  MPDeclareAnalyzer), sobre los mismos logs:
  - El modelo incluye End(E), Exactly1 y Absence2 de A, B y E. Nada sobre C ni D.
  - CONF: Dynamics 0,629, RULE-GAN 0,936, CVAE 0,999.
  - Plausibilidad estricta: 0,135, 0,484 y 0,991–0,996.
  - Con nuestro CONF (MINERful + pm4py), RULE-GAN da 0,878 de CONF y 0,662 estricta,
    porque pm4py no tiene End y `atmost1` no está mapeado.
- **Referencia de tiempos.** El ciclo medio de las 16 trazas de test que cumplen r1 es
  1,46 h; el de las 99 del train, 2,09 h. Entre los dos logs reales, el CTD ya vale
  0,69 h.
- **Ciclo medio generado:** Dynamics 0,30 h, RULE-GAN 0,80 h, CVAE 2,29 h.

**Correcciones en `evaluacion/metrics.py`** (no cambian ningún resultado de RE;
`por_corrida.csv` queda idéntico):
- `load_log`: con pandas ≥ 2 (entorno cvae), `to_datetime` dejaba en NaT los timestamps
  sin fracción de segundo: 2.304 de 2.310 en `comun/RunningExample/log.csv`. Ahora usa
  `format="ISO8601"` y avisa si quedan NaT.
- En `deep_generator` (pandas 1.5.3) no había NaT, así que la evaluación de 29.11 era
  válida.
- `compute_2gd` y `compute_conf` ordenaban cada traza por timestamp con un
  ordenamiento no estable. Con más de 16 eventos y empates (BPIC2012) podía
  reordenarlos. Ahora usan mergesort: los empates quedan en el orden del log.

**Configuración de los generadores:**
- **Dynamics: coincide con su `dg_prediction.py` de Zenodo.**
  - Usa el modelo de RunningExample que señala ese script (`20240411_C51DBDD1…`,
    shared_cat, n-grama 5, 100 neuronas).
  - Parámetros: `pred_log`, `Rules Based Random Choice`, `rep` 1, dos timestamps,
    `include_org_log` False.
  - Con `max_trace_size` 5, el bucle genera como mucho 4 actividades.
- **RULE-GAN:**
  - El modelo reentrenado tiene los hiperparámetros de V4 (64/4/3/256/16, tasas
    1e-4/2e-4, betas 0/0,9).
  - El entrenador no tiene esquemas que dependan del total de épocas, así que entrenar
    801 equivale a las primeras 801 de una corrida de 1.000.
  - **Error en la codificación del fin de traza.** `GANSamplesCreator.create_samples`
    deja en ceros las posiciones posteriores a la última actividad y nunca escribe el
    token `end`:
    - en el train de RE, 313 de 433 trazas tienen una fila de relleno en cero y ninguna
      fila tiene `end`;
    - el generador termina en softmax, así que no puede producir ceros;
    - después de A-B-C-E, la 5.ª posición sale casi uniforme (`end` 0,195, `start` 0,155,
      el resto entre 0,091 y 0,159);
    - el decodificador solo corta si muestrea `end`, de ahí las trazas con una actividad
      después de E (54% en 29.11).
    Afecta a todos los modelos RULE-GAN entrenados, incluidas las búsquedas de 29.7 a
    29.10.
- **CVAE:**
  - Hiperparámetros del paper; `load_state_dict` estricto.
  - Genera con z ~ N(0, 1) y la condición `deviant`, y decodifica con argmax, como su
    `generate_log`. `IS_AUTOREGRESSIVE` no lo usa el código.
  - Su código normaliza el tiempo con el percentil 95 del TRAIN (21,0 min) y lo
    desnormaliza con el del log completo (20,6 min).

### 29.13 Corrección del fin de traza en RULE-GAN y grilla repetida en RE y PE (2026-11-27)

**Decisión del usuario:** corregir RULE-GAN y repetir la grilla en RE y PE. Los cambios
de métricas de 29.12 (RED de referencia, 2GD con relleno de inicio y fin, CONF al estilo
CVAE) no se aplicaron.

**Corrección (commit a7f7cc6):**
- `GANSamplesCreator.create_samples(..., relleno_end=True)` llena las posiciones
  posteriores a la última actividad con el one-hot de `end` en actividad y rol, con
  dur = wait = 0. Ordena los eventos por `start_timestamp` con mergesort.
- `GANTrainerV2` usa como `max_trace_size` el largo máximo del log + 1, así toda traza
  tiene al menos un `end`. Lo registra en `model_parameters.json` (`relleno_end: true`).
- GANTrainer v1 no cambia.
- En RE, V4 corregida (última época, T = 1) da 96,8% de variantes reales en 500 trazas
  libres: ABDE 235, ABDCE 133, ABCE 116.

**Grilla repetida** (`experimentos/rule_gan/busqueda/<log>/grilla_fin/`):
- Semilla 0, las 12 configuraciones de 29.8, todas reentrenadas (sin reutilizar).
- Duración: RE 31 min y PE 2,5 h.
- El objetivo se normaliza por la V4 corregida de cada log, así que no se compara en
  valor absoluto con el de 29.10. Las métricas sí, porque usan la misma validación.

**Ganadoras:**

| Log | Ganadora | Cabezas | ff_dim | Tasas (crítico, generador) | Época | T | Objetivo | 2.ª |
|---|---|---|---|---|---|---|---|---|
| RE | G02 | 2 | 128 | (1e-4, 2e-4) | 801 | 0,6 | 0,571 | G08 (4, 128, 1e-4/2e-4): 0,750 |
| PE | G08 | 4 | 128 | (1e-4, 2e-4) | 1000 | 0,5 | 0,915 | V4 (4, 256, 1e-4/2e-4): 0,979 |

En la grilla de 29.10 las ganadoras eran V4 en RE y G09 en PE.

**Métricas absolutas en validación**, comparadas con un piso real contra real (5
muestras del subtrain del tamaño de la validación, contra la validación):

| Log | Modelo | RED | CTD (s) | 2GD | freq_act | 1-CONF | div_gap |
|---|---|---|---|---|---|---|---|
| RE | Ganadora 29.10 (V4, con el error) | 0,028 | 3.546 | 0,122 | 0,017 | 0,097 | 0,097 |
| RE | Ganadora nueva (G02) | 0,025 | 3.378 | 0,031 | 0,010 | 0,005 | 0,003 |
| RE | Subtrain contra validación | 0,023 | 3.670 | 0,030 | 0,012 | 0,000 | 0,006 |
| PE | Ganadora 29.10 (G09, con el error) | 0,101 | 1.223.448 | 0,817 | 0,130 | 0,373 | 0,157 |
| PE | Ganadora nueva (G08) | 0,020 | 1.647.512 | 0,581 | 0,095 | 0,292 | 0,115 |
| PE | Subtrain contra validación | 0,059 | 1.872.668 | 0,081 | 0,069 | 0,065 | 0,156 |

El modelo DECLARE de CONF se descubre en el subtrain, así que el 1-CONF del piso es
dentro de muestra.

- **RE:** la ganadora queda en el piso real contra real en todas las métricas. Las 12
  configuraciones bajan 2GD (de 0,11–0,15 a 0,03–0,05), 1-CONF (de 0,10–0,14 a
  0,005–0,024) y div_gap (de 0,09–0,12 a 0,003–0,017).
- **PE:** las métricas de tiempo y diversidad quedan en el piso o por debajo. El
  control-flow sigue lejos: 2GD 7 veces el piso y 1-CONF 4,5 veces.
  - La ganadora (época 1000, T = 0,5) genera 432 variantes en 500 trazas libres. Solo
    el 4,0% son variantes del subtrain, que tiene 62 variantes en 406 trazas.
  - Los largos sí se parecen: media 15,5 generada contra 16,4 real, mediana 18 en
    ambas. El percentil 25 es 8 contra 17 (más trazas cortas).
  - El relleno con `end` es el 63,5% de las filas del tensor de entrenamiento en PE y
    el 28,7% en RE.
  - La estimación de Wasserstein del crítico en la última iteración va de 1,2 a 3,1 en
    PE y de −0,08 a 0,15 en RE (12 configuraciones en cada log).

**Tasas de aprendizaje:** las cuatro configuraciones con (1e-4, 2e-4) (V4, G02, G05,
G08) son las cuatro primeras en RE. En PE son 1.ª (G08), 2.ª (V4), 6.ª (G05) y última
(G02).

**Época y temperatura elegidas:**
- La última época (1000) se elige en 7 de 12 configuraciones en RE y en 3 de 12 en PE,
  incluida la ganadora de PE.
- RE: T = 0,5 en 7 configuraciones, 0,6 en 3, 0,7 y 1,0 en una cada una.
- PE: T = 0,5 en 6, 0,7 y 0,85 en 2 cada una, 0,6 y 1,15 en una cada una.
- La ganadora de PE quedó en 0,5, el mínimo de la grilla.

**Trazas vacías:** en RE ninguna. En PE aparecen en 8 configuraciones (0,2% en G08 y
G12; 10,8% en G02). Se descartan y no entran al objetivo. En la grilla de 29.10 no
había.

**Consecuencia:** los resultados de RULE-GAN de 29.11 (r1 en RE) vienen del modelo con
el error y no se volvieron a generar.

### 29.14 Configuración de RULE-GAN común a todos los logs (2026-11-28)

**Decisión del usuario:** fijar los hiperparámetros de RULE-GAN y usar los mismos en
todos los logs. Con eso quedan elegidas la arquitectura y la configuración de
entrenamiento de cada log. Reemplaza la decisión de 29.8 de elegir una configuración por
log.

**Elección: G08**, la mejor en conjunto en la grilla de 29.13. Cada objetivo es relativo a
la V4 de su log.

| Config. | Cabezas | ff_dim | Tasas (crítico, generador) | RE (puesto) | PE (puesto) | Medio | Peor |
|---|---|---|---|---|---|---|---|
| **G08** | 4 | 128 | (1e-4, 2e-4) | 0,750 (2.º) | 0,915 (1.º) | **0,833** | **0,915** |
| V4 | 4 | 256 | (1e-4, 2e-4) | 0,752 (3.º) | 0,979 (2.º) | 0,865 | 0,979 |
| G02 | 2 | 128 | (1e-4, 2e-4) | 0,571 (1.º) | 1,287 (12.º) | 0,929 | 1,287 |
| G05 | 2 | 256 | (1e-4, 2e-4) | 0,868 (4.º) | 1,094 (6.º) | 0,981 | 1,094 |
| G12 | 4 | 256 | (4e-4, 1e-4) | 0,982 (5.º) | 1,007 (3.º) | 0,994 | 1,007 |

- G08 es la primera por objetivo medio, por puesto medio (1,5) y por peor caso.
- En los dos logs, la validación eligió para G08 la última época (1000) y T = 0,5.
  Quedan fijas.

**Configuración final:**

| Hiperparámetro | Valor |
|---|---|
| d_model, bloques, cabezas, ff_dim, time2vec_dim | 64, 3, 4, 128, 16 |
| Tasas de Adam (crítico, generador), betas | 1e-4, 2e-4; (0; 0,9) |
| bg_lambda, ct_lambda | 0, 0 |
| Dropout, dimensión latente, lote, pasos del crítico, λ del gradient penalty | 0,1; 64; 32; 5; 10 |
| Normalización de tiempos, rp_sim | lognorm, 0,85 |
| Iteraciones | 1.000; se genera con el último checkpoint |
| Temperatura de muestreo | 0,5 |
| Codificación del fin de traza | relleno con `end`, largo máximo + 1 (29.13) |

**Implementación:**
- `rule_gan/entrenar.py`: `HIPERPARAMETROS` es G08. Respecto de V4 solo cambia
  `ff_dim` (256 → 128).
- `rule_gan/generar.py`: `TEMPERATURA = 0,5` por defecto; `--temperatura` ya no es
  obligatorio. `--epoca` ya usaba el último checkpoint por defecto.
- `buscar_amplia.py` y `buscar_grilla.py` pasan la arquitectura de cada configuración,
  así que la V4 de referencia no cambia. Verificado: la primera configuración de
  `grilla()` sigue teniendo `ff_dim` 256.
- README de `experimentos/` actualizado (pasos y selección del modelo).

**Límites de la elección:**
- Se basa en RE y PE. BPIC2012, ConsultaDataMining y Traffic Fines no tienen búsqueda
  en validación.
- Las dos últimas variables quedaron en el borde de lo evaluado: 1000 es el último
  checkpoint y 0,5 la menor temperatura de la grilla.
- d_model, bloques, time2vec_dim y las λ auxiliares se fijaron con la búsqueda amplia de
  29.7, entrenada con el error del fin de traza. Después de la corrección solo se
  reevaluaron cabezas, ff_dim y tasas.
- En PE, el control-flow sigue lejos del piso real contra real (29.13).
- **Una iteración** son 5 pasos del crítico con 16 trazas reales cada uno (muestreadas
  con reemplazo) y 1 paso del generador. 1.000 iteraciones son 80.000 trazas reales
  muestreadas. En pasadas por el train completo:

  | Log | Casos de train | Pasadas |
  |---|---|---|
  | RunningExample | 433 | 185 |
  | PurchasingExample | 507 | 158 |
  | ConsultaDataMining | 770 | 104 |
  | BPIC2012 | 3.747 | 21 |
  | Traffic Fines | 103.691 | 0,77 |

  Los de BPIC2012 y Traffic Fines dependen de su preprocesamiento, que sigue pendiente.

### 29.15 Parada temprana de RULE-GAN (2026-11-28)

**Decisión del usuario:** RULE-GAN se entrena con parada temprana, con los mismos valores
en todos los logs:
- se evalúa cada 100 iteraciones;
- se detiene tras 10 evaluaciones seguidas sin mejorar o a las 10.000 iteraciones;
- se genera con el mejor checkpoint.

La duración resulta por log. Reemplaza las 1.000 iteraciones fijas de 29.14.

**Por qué:**
- Una iteración muestrea pocas trazas (29.14). 1.000 iteraciones fijas son 185 pasadas
  por el train en RE y 0,77 en Traffic Fines.
- En RE y PE, el mejor checkpoint de G08 fue el último (1000).
- Curva del objetivo de G08 con T = 1, cada 100 iteraciones (grilla de 29.13):
  - RE baja en todas: 9,89; 4,91; 3,31; 2,61; 1,53; 1,21; 1,08; 1,01; 0,90; 0,81.
  - PE oscila: 2,99; **1,54**; 1,97; 1,88; 2,08; **1,30**; 1,94; 1,47; **1,11**; **0,98**.
    Hubo 3 evaluaciones seguidas sin mejorar.

**Early stopping en los otros generadores** (verificado en su código):
- **Dynamics** (`GenerativeLSTM/model_training/models/model_shared_cat.py`): `EarlyStopping`
  sobre `val_loss`, paciencia 40 épocas, máximo 200.
- **CVAE, versión del paper** (`repo_icpm2024`, c3be4b0, `config_example.py`): paciencia
  100 épocas, mejora mínima 1 (absoluta) en la pérdida de validación, máximo 20.000.
  La versión nueva del repositorio usa paciencia 500 y mejora mínima del 5%.
- En una GAN no hay una pérdida de validación equivalente: la del crítico se mide contra un
  crítico que también cambia, y llega a ser negativa. Por eso el criterio es el objetivo de
  validación de la selección.

**Implementación:**
- **`GANTrainerV2`:**
  - Llama a `_al_completar_iteracion(completadas)` al final de cada iteración; si devuelve
    True, sale del bucle. Por defecto no hace nada.
  - `_model_params()` arma el diccionario de `model_parameters.json`, que ahora incluye
    `iteraciones`.
- **`rule_gan/entrenar.py`:**
  - Los checkpoints se guardan desde el gancho, con la misma regla de antes (101, 201, …
    y la última iteración). Ya no se intercepta el `print` del entrenador.
  - `PARADA_TEMPRANA` = paciencia 10, máximo 10.000, T = 0,5, 5 logs generados por
    evaluación (del tamaño de la validación).
  - En cada checkpoint se calcula el objetivo de `seleccion.py`, con cada métrica dividida
    por la del primer checkpoint. Mejora = objetivo estrictamente menor que el mejor.
  - Guarda la curva en `parada_temprana.csv`. En `entrenamiento.json` quedan el motivo
    (`paciencia` o `maximo`), la mejor iteración, su objetivo y la referencia.
  - La línea de comandos usa la parada por defecto; `--sin-parada` entrena 1.000
    iteraciones fijas.
  - La parada exige `--conjunto subtrain`: como la validación decide la parada, el
    modelo final se entrena con el subtrain (346 casos en RE, 406 en PE). CVAE también
    entrena con el subtrain y para con la validación (29.11).
- **Búsquedas:** `buscar_amplia.py` y `buscar_grilla.py` entrenan sin parada, como antes.
- **`rule_gan/generar.py`:** usa por defecto la mejor iteración de la parada (el último
  checkpoint si el modelo no tiene parada). Toma `TEMPERATURA` de `entrenar.py`.

**Verificación** (RE, semilla 0, un entrenamiento por proceso):
- Dos entrenamientos fijos de 301 iteraciones dan pesos idénticos en 101, 201 y 301
  (diferencia máxima 0,0). Uno con parada da los mismos pesos: evaluar durante el
  entrenamiento no altera el entrenamiento.
- Con paciencia 2 y máximo 601, el objetivo mejoró en todas las evaluaciones (1,00 en
  101 → 0,19 en 601) y paró por máximo.
- Con un objetivo forzado que nunca mejora y paciencia 2, paró en 301 por paciencia y
  eligió 101.

### 29.16 Comparación en PurchasingExample con r1, escenario restrictivo (2026-11-28)

**Pedido del usuario:** generar en PE con los tres enfoques (CVAE, Dynamics y RULE-GAN)
el escenario restrictivo y evaluar las seis dimensiones.

**Regla: la eligió Claude en ausencia del usuario (pendiente de confirmar).**
- r1 = Choose best option >> Settle Conditions With Supplier (directly-follows, como r1
  en RE). Está en `experimentos/comun/PurchasingExample/reglas/`, junto con las otras
  cinco reglas de Dynamics para PE y su soporte.
- En PE no hay empates de inicio, así que `cumple_regla` y `case_satisfies_rule`
  coinciden.
- La cumplen 413 de 608 casos (67,9%; 52 variantes): train 376 de 507, subtrain 314 de
  406, validación 62 de 101 y test 37 de 101.

**Configuración** (5 corridas por enfoque, semillas 0 a 4, 101 trazas por corrida = casos
de test; presupuesto de 10x en los que rechazan). Los pasos corrieron en serie
(Dynamics, CVAE, RULE-GAN), sin competir por la CPU.
- **Dynamics:**
  - su modelo publicado de PE (`20240410_1DE076F0…`), `Rules Based Random Choice`;
  - con la corrección B (29.3).
- **RULE-GAN:**
  - G08 (29.14) con parada temprana (29.15), entrenado con el subtrain (406 casos);
  - paró por paciencia en la iteración 4.101;
  - mejor checkpoint: 3.101 (objetivo 0,469, relativo al primer checkpoint). Duró 2.276 s.
  - Genera con ese checkpoint y T = 0,5, y acepta la traza si cumple r1. Por corrida:
    160–189 intentos y 0–4 trazas vacías.
- **CVAE:**
  - c3be4b0 con los hiperparámetros del paper;
  - TRAIN = subtrain, VAL = validación, etiqueta `deviant` si cumple r1;
  - early stopping en la época 1.531 (paciencia 100, min_delta 1), con el checkpoint de
    la 1.500. Duró 4.742 s.

**Resultados** (`experimentos/resultados/PurchasingExample/r1_directly_ChooseBestOption_SettleConditions/`;
media ± desviación de 5 corridas).
- La fidelidad se mide contra las 37 trazas de test que cumplen r1 (18 variantes).
- Plausibilidad y novedad válida aparecen dos veces:
  - con pm4py, que es lo que sale de `evaluar.py`;
  - con la semántica estándar de DECLARE (`conformidad_estandar.py`, ver Hallazgo 1).

| Dimensión | Métrica | Train filtrado | Dynamics | RULE-GAN | CVAE | CVAE + rechazo |
|---|---|---|---|---|---|---|
| Eficiencia | Entrenamiento (s) | | (publicado) | 2.276 (por log) | 4.742 (por regla) | 4.742 (por regla) |
| | Generación (s) | | 104,6 ± 9,9 | 0,8 ± 0,5 | 5,8 ± 0,1 | 9,6 ± 3,5 |
| | Intentos por traza | | 1,81 ± 0,16 | 1,69 ± 0,12 | 1,00 | 1,01 ± 0,01 |
| Fidelidad | RED | 0,085 | 0,154 ± 0,000 | 0,096 ± 0,003 | 0,101 ± 0,005 | 0,101 ± 0,006 |
| | CTD (h) | 1.107 | 1.661 ± 0,2 | 1.247 ± 22 | 1.089 ± 37 | 1.089 ± 37 |
| | 2GD | 0,064 | 0,623 ± 0,010 | 0,280 ± 0,009 | 0,168 ± 0,003 | 0,167 ± 0,003 |
| | freq_act | 0,056 | 0,218 ± 0,008 | 0,116 ± 0,004 | 0,083 ± 0,003 | 0,082 ± 0,004 |
| | 2GD sin las actividades de r1 | 0,070 | 0,653 ± 0,010 | 0,286 ± 0,008 | 0,185 ± 0,003 | 0,184 ± 0,004 |
| Novedad | Trazas nuevas | 0 | 1,000 | 0,857 ± 0,030 | 0,525 ± 0,032 | 0,521 ± 0,033 |
| | Variantes nuevas | 0 | 1,000 | 0,974 ± 0,010 | 0,825 ± 0,044 | 0,817 ± 0,040 |
| | Novedad no pedida | 0 | 1,000 | 0,857 ± 0,030 | 0,515 ± 0,035 | 0,521 ± 0,033 |
| Control | Cumplen r1 | 1 | 1 | 1 | 0,990 ± 0,010 | 1 |
| Plausibilidad | CONF (pm4py) | 0,943 | 0,700 ± 0,011 | 0,865 ± 0,018 | 0,920 ± 0,006 | 0,919 ± 0,006 |
| | CONF (semántica estándar) | 0,998 | 0,755 ± 0,013 | 0,914 ± 0,015 | 0,997 ± 0,002 | 0,997 ± 0,002 |
| | Estricta (pm4py) | 0,559 | 0,101 ± 0,016 | 0,503 ± 0,025 | 0,364 ± 0,049 | 0,356 ± 0,045 |
| | Estricta (semántica estándar) | 0,981 | 0,238 ± 0,036 | 0,749 ± 0,035 | 0,978 ± 0,011 | 0,978 ± 0,011 |
| | Rol-actividad | 1 | 0,454 ± 0,008 | 0,966 ± 0,005 | (sin roles) | (sin roles) |
| | Novedad válida (pm4py) | 0 | 0,101 ± 0,016 | 0,360 ± 0,023 | 0,006 ± 0,005 | 0,006 ± 0,005 |
| | Novedad válida (semántica estándar) | 0 | 0,238 ± 0,036 | 0,606 ± 0,039 | 0,493 ± 0,043 | 0,499 ± 0,041 |
| Diversidad | Damerau-Levenshtein (referencia: 0,201) | 0,173 | 0,668 ± 0,009 | 0,333 ± 0,011 | 0,107 ± 0,011 | 0,106 ± 0,010 |
| | Variantes / trazas (referencia: 0,486) | 0,133 | 0,992 ± 0,011 | 0,752 ± 0,022 | 0,196 ± 0,026 | 0,186 ± 0,018 |

En el test que cumple r1, CONF y la plausibilidad estricta valen 0,916 y 0,324 con pm4py,
y 1 y 1 con la semántica estándar.

**Hallazgo 1: la conformidad DECLARE de pm4py 2.7.17 no sigue la semántica estándar.**
CONF, la plausibilidad estricta y la novedad válida usan
`pm4py.algo.conformance.declare.variants.classic.apply_list`. Casos mínimos:

| Restricción y traza | Semántica estándar | pm4py 2.7.17 |
|---|---|---|
| chainresponse(A, B) en A B C B | cumple | viola |
| altresponse(A, B) en A A B | viola | cumple |
| altprecedence(A, B) en A C | cumple (en vacío) | viola |

- **chain y alternas:** pm4py ordena juntas las apariciones de A y B y exige que alternen
  A B A B. Por eso una B repetida después del par cuenta como violación.
- **altresponse:** `__check_alt_response` recorre `model['response']` en vez de
  `model['altresponse']`. `metricas_cambio._modelo_de` (igual que
  `metrics._minerful_to_pm4py_model`) agrega `response` vacío cuando hay `altresponse`.
  Si el modelo no tiene response propio (como en RE), altresponse nunca se evalúa.
- **En PE**, chainresponse(Create RfQ, Analyze RfQ):
  - MINERful la incluye con soporte por traza ≥ 0,9 en el train, y con la semántica
    estándar no la viola ninguna traza real;
  - pm4py la da por violada en el 43,4% del train filtrado y en el 67,6% del test que
    cumple r1: las trazas con Amend RfQ, que repiten Analyze RfQ.
  - En CVAE la viola el 63,6% de las trazas según pm4py y el 2,2% según la semántica
    estándar. Su segunda variante (18%) repite Analyze RfQ.
  - Con la semántica estándar, el orden en plausibilidad pasa a ser CVAE (0,978, igual que
    el train filtrado), RULE-GAN (0,749), Dynamics (0,238). Con pm4py era RULE-GAN 0,503,
    CVAE 0,364.
- **En RE con r1 (29.11):** CONF sube 0,02 (Dynamics 0,535 → 0,557; RULE-GAN
  0,878 → 0,896). La plausibilidad estricta y la novedad válida dan los mismos valores
  con las dos semánticas.
- **Selección y parada temprana:** `seleccion.py` calcula 1-CONF con la misma función, así
  que esto también entra en la selección de la grilla (29.10, 29.13, 29.14) y en la parada
  temprana (29.15). No se midió cuánto cambian.
- `evaluar.py` y `evaluacion/metrics.py` siguen usando pm4py.
  `experimentos/conformidad_estandar.py` calcula las dos versiones sobre los mismos
  logs y el mismo modelo, y escribe `conformidad_estandar.csv`. Reproduce exactamente
  los valores de pm4py de `evaluar.py`.
- **Pendiente: decisión del usuario** sobre qué conformidad usar en `evaluar.py` y en
  `seleccion.py` (se relaciona con el cambio 3 de 29.12, CONF con Declare4Py).

**Hallazgo 2: la referencia de tiempos está en otro régimen que el train.**
- La división es cronológica:
  - subtrain: inicios del 1-ene al 27-abr-2011;
  - validación: 28-abr al 18-jun;
  - test: 20-jun al 13-oct.
- El ciclo crece a lo largo del log. Por deciles de inicio, la media va de 216 h a
  1.136 h; el último decil baja a 352 h, porque el log termina el 14-oct.
- Ciclo medio (mediana) por conjunto:

  | Conjunto | Media | Mediana |
  |---|---|---|
  | Subtrain | 377 h | 283 h |
  | Validación | 846 h | 351 h |
  | Test | 740 h | 234 h |
  | Test que cumple r1 | 1.667 h | 1.999 h |
  | Train filtrado | 563 h | 321 h |

- Por eso el train filtrado ya da un CTD de 1.107 h, y el CTD de los generadores (1.089 a
  1.661 h) mide sobre todo ese corrimiento.
- Ciclo medio generado: Dynamics 5,9 h, RULE-GAN 420 h, CVAE 706 h.

**Hallazgo 3: RULE-GAN termina antes de Pay Invoice en el 25,9% de las trazas** (131 de
505).
- Las trazas reales que cumplen r1 terminan todas en Pay Invoice. En el train, las que no
  terminan ahí acaban en Analyze RfQ (93) o Analyze Purchase Requisition (38).
- 130 de esas 131 terminan en una actividad en la que no termina ninguna traza del train:
  - Authorize Supplier's Invoice payment: 100;
  - Release Supplier's Invoice: 17;
  - Approve Purchase Order for payment: 6;
  - Settle Dispute With Supplier: 3;
  - Send Invoice: 2;
  - Create Purchase Order y Confirm Purchase Order: 1 cada una.

  La restante termina en Analyze RfQ.
- No es el límite de largo: `max_trace_size` es 45, y estas trazas tienen entre 10 y 27
  actividades.
- El modelo DECLARE no tiene restricciones sobre el fin, así que la plausibilidad no lo
  detecta. Su variante más frecuente es el camino principal real (12,7%).

**Hallazgo 4: la novedad viene casi toda de repeticiones inmediatas que el log real no
tiene.**
- En el log completo de PE ninguna traza repite una actividad de forma inmediata (A A):
  0 de 608.
- Trazas generadas con al menos una repetición inmediata:

  | Enfoque | Todas | Entre las nuevas | Actividades más repetidas |
  |---|---|---|---|
  | Dynamics | 62,2% | 62,2% | Create RfQ, Settle Conditions, Analyze RfQ |
  | RULE-GAN | 76,2% | 88,9% | Analyze RfQ, Pay Invoice, Release Supplier's Invoice |
  | CVAE | 49,7% | 94,7% | Amend RfQ, Analyze RfQ |

- El modelo DECLARE (soporte ≥ 0,9) no tiene ninguna restricción que lo impida, así que
  esas trazas cuentan como novedad válida.
- Novedad válida con la semántica estándar, sin y con las trazas con repetición
  inmediata:

  | Enfoque | Con todas | Sin las de repetición inmediata |
  |---|---|---|
  | Dynamics | 0,238 ± 0,036 | 0,166 ± 0,037 |
  | RULE-GAN | 0,606 ± 0,039 | 0,095 ± 0,027 |
  | CVAE | 0,493 ± 0,043 | 0,006 ± 0,005 |
  | CVAE + rechazo | 0,499 ± 0,041 | 0,006 ± 0,005 |

- En RE con r1 (29.11, modelo RULE-GAN anterior a la corrección del fin) el log real
  tampoco tiene repeticiones inmediatas. Las tienen el 15,0% de las trazas de Dynamics
  (Task C), el 13,1% de las de RULE-GAN (Task E, Task C) y el 0,9% de las de CVAE.

**Variantes de los otros enfoques** (505 trazas por enfoque):
- **Dynamics:**
  - 493 variantes; ninguna traza está en el train;
  - largo medio 26,4 (referencia 21,4);
  - el 9,5% termina en Settle Conditions, justo al cumplir r1, y el 5,9% en Pay Invoice;
  - absence(Amend Purchase Requisition) la viola el 47,9%.

  Es el comportamiento de 29.3: al cumplirse la regla, elige la siguiente actividad al
  azar.
- **CVAE:**
  - 42 variantes; el 47,5% de las trazas está en el train;
  - el camino principal es el 24,8%, y el mismo camino con Analyze RfQ repetido es el 18%;
  - todas terminan en Pay Invoice.
  - Con rechazo casi no cambia (cumplen r1: 0,990 → 1).

**Limitaciones de la medición:**
- **La referencia de fidelidad es chica:** 37 trazas y 18 variantes. El 91,9% de ellas
  está en el train.
- **Variantes / trazas depende del tamaño del log.** La referencia tiene 37 trazas y los
  generados 101 por corrida, así que no se comparan directamente.
- **Plausibilidad estricta por vecindario vacía:** las 8 restricciones del modelo (soporte
  ≥ 0,9) no tocan las actividades de r1. Todas son globales, por eso estricta = estricta
  global.
- **El entrenamiento de Dynamics no se midió**, porque se usa su modelo publicado.
- **CVAE se entrena una vez por regla**; RULE-GAN y Dynamics, una vez por log.
- **CVAE no genera duraciones** (inicio = fin) y no tiene roles.

### 29.17 Métricas ajustadas a su definición original y a la semántica DECLARE estándar (2026-11-28)

**Pedido del usuario.** Ajustar el cálculo de las métricas a su documento de definiciones
(RED, CTD, 2GD, CONF, secuencias únicas, SPE, KL). Donde haya diferencias, elegir la
versión más realista y decir por qué.

**Origen de las definiciones (verificado):**
- Graziosi et al. (arXiv 2411.02131) no definen RED, CTD ni 2GD. Las toman de
  Chapela-Campa et al. (BPM 2023), implementadas en `log_distance_measures` 2.0.0, el
  paquete que usa `experimentos/cvae/repo/evaluation/compute_log_distance_measure.py`.
- CONF en Graziosi et al.: "average number of declare constraints satisfied by the
  generated traces", con restricciones minadas "from the event log with a support of
  90%". La nota 8 dice que solo se usan las variantes generadas que no están en el train.
- El repositorio de CVAE mina el modelo DECLARE con Declare4Py sobre el log completo
  (`dataset_info['FULL']`), no sobre el train.
- En Graziosi et al., KL solo aparece como regularizador del VAE. SPE no aparece ni ahí
  ni en el código de `log_distance_measures`.

**Cambios en `experimentos/evaluar.py`:**

| Métrica | Antes | Ahora |
|---|---|---|
| RED | Posición del inicio de cada evento dentro del ciclo, en [0, 1] | **RED**: horas enteras desde el inicio del caso, con Wasserstein, igual a `log_distance_measures` con `discretize_type=START` y bins de 1 h. La anterior pasa a **RED_norm**. |
| 2GD | Variación total entre bigramas, sin inicio ni fin | **2GD**: con los bigramas de inicio y fin de traza, en proporciones. La anterior pasa a **2GD_sin_bordes**. |
| CONF y plausibilidad | MINERful + pm4py, solo plantillas de pm4py (8 restricciones en PE, 13 en RE) | Todas las plantillas que propone MINERful con soporte ≥ 0,9, filtradas con el soporte estándar ≥ 0,9 en el train; verificador estándar (`evaluacion/declare_estandar.py`). 181 restricciones en PE y 35 en RE. |
| CONF_nuevas | — | CONF solo sobre las trazas generadas que no están en el train (nota 8 de Graziosi et al.) |
| novedad_validada | Implementada, sin usar | Fracción de las trazas nuevas que aparecen en el test que cumple la regla |
| CTD | — | Sin cambio. `log_distance_measures` agrupa en bins de 1 h; la diferencia es menor que 1 h. |

- **Comparación con `log_distance_measures`** (entorno cvae), sobre la corrida 1 de
  RULE-GAN en PE:
  - RED: 859,35 h con las dos implementaciones.
  - 2GD con relleno, normalizada a proporciones: 0,2748 con las dos.
- **2GD se compara en proporciones y no en conteos**, a diferencia de
  `log_distance_measures`. Con conteos, el tamaño cuenta (29.12): con la misma
  distribución, 99 contra 16 trazas da 0,722.
- **GENESIS y la selección de RULE-GAN no cambian.** `discover_conf_model` y
  `compute_conf` mantienen por defecto `plantillas="pm4py"` y `verificador="pm4py"`, así
  que `evaluacion/evaluator.py` y `experimentos/rule_gan/seleccion.py` dan lo mismo
  que antes.
- **Pruebas:** `validation/test_declare_estandar.py` (35 pruebas). Pasan 77 de 77 junto
  con `test_metricas_cambio.py` y `test_plantillas_declare.py`.

**Hechos verificados al armar el modelo con todas las plantillas:**
- **Plantillas que pm4py descartaba.** En PE, MINERful propone 187 restricciones con
  soporte por traza ≥ 0,9, y pm4py solo chequeaba 8. Las descartadas eran NotPrecedence
  51, NotChainSuccession 47, NotChainResponse 47, AtMost1 19, NotResponse 8,
  NotCoExistence 3, NotSuccession 2 y NotChainPrecedence 2. En RE se descartaban 30 de
  43, entre ellas End(Task E) y AtMost1 de las 5 actividades.
- **Nombres con apóstrofo.** MINERful los quita ("Supplier's" sale como "Suppliers").
  Los nombres se resuelven contra las actividades del log.
- **Orden de los argumentos en la familia Succession.** El texto de 'Constraint' los
  trae invertidos. Con el orden invertido, AlternateSuccession, ChainSuccession y
  NotSuccession reproducen exactamente el soporte de MINERful en RE (8 de 8); con el
  orden del texto, ninguna. En PE, Succession(Analyze RfQ, Create RfQ) da 0,075 con el
  orden del texto y 1,0 invertida (MINERful: 0,925). Es la misma inversión que ya hacía
  `_minerful_to_pm4py_model` con las columnas Activation/Target.
- **El soporte de MINERful no cuenta el cumplimiento vacío.** Por ejemplo,
  AlternatePrecedence(Task A, Task C) en RE da 0,506 en MINERful y 1,0 con
  cumplimiento vacío.
- **Sus negativas no siempre coinciden con DECLARE.** NotSuccession(Amend RfQ, Analyze
  RfQ) en PE tiene 0,925 en MINERful y 0,6 con la semántica estándar, en cualquiera de
  los dos órdenes. Es la única restricción de PE que descarta el filtro.
- **Negativas agrupadas.** Las variantes que solo difieren en la activación se agrupan:
  NotResponse, NotPrecedence y NotSuccession en `notsuccession`; las tres Chain en
  `notchainsuccession`.

**Resultados reevaluados, PE con r1** (media de 5 corridas):

| Métrica | Train filtrado | Dynamics | RULE-GAN | CVAE | CVAE + rechazo |
|---|---|---|---|---|---|
| RED (h) | 722,5 | 1.091,5 | 865,6 | 716,8 | 716,6 |
| RED_norm | 0,085 | 0,154 | 0,096 | 0,101 | 0,101 |
| CTD (h) | 1.106,7 | 1.661,0 | 1.247,4 | 1.089,4 | 1.089,0 |
| 2GD | 0,059 | 0,612 | 0,269 | 0,153 | 0,152 |
| 2GD_sin_bordes | 0,064 | 0,623 | 0,280 | 0,168 | 0,167 |
| Trazas nuevas | 0 | 1,000 | 0,857 | 0,525 | 0,521 |
| Novedad validada | — | 0 | 0 | 0 | 0 |
| CONF | 0,999 | 0,830 | 0,983 | 1,000 | 1,000 |
| CONF_nuevas | — | 0,830 | 0,981 | 0,999 | 0,999 |
| Plausibilidad estricta | 0,926 | 0,051 | 0,182 | 0,950 | 0,950 |
| Novedad válida | 0 | 0,051 | 0,040 | 0,465 | 0,471 |

- **Trazas que violan alguna restricción, por plantilla** (Dynamics / RULE-GAN / CVAE):
  - atmost1: 0,927 / 0,806 / 0,028;
  - notchainsuccession: 0,758 / 0,261 / 0,022;
  - notsuccession: 0,848 / 0,040 / 0.
  - En el test que cumple r1, solo atmost1: 0,081.
- **Repeticiones de CVAE que el modelo no detecta.** Sus repeticiones inmediatas son de
  Amend RfQ (237) y Analyze RfQ (168). Son las 2 actividades de 21 que no tienen
  atmost1: se repiten en el log real, pero nunca de forma inmediata. MINERful no propone
  restricciones de una actividad consigo misma.
- **CONF queda cerca de 1** porque la mayoría de las 181 restricciones son negativas y se
  cumplen en vacío.

**Resultados reevaluados, RE con r1:**

| Métrica | Train filtrado | Dynamics | RULE-GAN | CVAE | CVAE + rechazo |
|---|---|---|---|---|---|
| RED (h) | 0,140 | 0,500 | 0,521 | 0,458 | 0,454 |
| RED_norm | 0,014 | 0,063 | 0,130 | 0,102 | 0,102 |
| 2GD | 0 | 0,343 | 0,173 | 0,004 | 0,002 |
| 2GD_sin_bordes | 0 | 0,284 | 0,153 | 0,005 | 0,003 |
| CONF | 1,000 | 0,783 | 0,910 | 0,999 | 0,999 |
| CONF_nuevas | — | 0,749 | 0,835 | 0,962 | 0,936 |
| Plausibilidad estricta | 1,000 | 0,135 | 0,456 | 0,989 | 0,989 |
| Novedad válida | 0 | 0 | 0 | 0 | 0 |

**No implementadas:** SPE, porque no hay definición en las fuentes, y KL.

### 29.18 Repetición inmediata en el modelo DECLARE y reentreno de RULE-GAN con la selección nueva (2026-11-28)

**Decisiones del usuario:**
- Agregar al modelo DECLARE las restricciones de repetición inmediata.
- Reentrenar RULE-GAN con la selección nueva: CONF estándar con todas las plantillas y
  2GD con inicio y fin.
- No repetir la grilla: se mantiene la configuración G08 (29.14).

**Cambios:**
- **Modelo DECLARE** (`evaluacion/metrics.py::_minerful_a_modelo_estandar`).
  - Para cada actividad se agrega la candidata NotChainSuccession(a, a): a nunca va
    seguida inmediatamente de a. MINERful no propone restricciones de una actividad
    consigo misma.
  - Pasa por el mismo filtro de soporte estándar ≥ 0,9 que las demás.
  - Ninguna actividad del train se repite seguida, así que entran todas: el modelo
    queda en 202 restricciones en PE (21 de repetición inmediata) y 40 en RE (5).
- **`experimentos/rule_gan/seleccion.py`.**
  - 1-CONF usa el verificador estándar, con el modelo de todas las plantillas minado del
    subtrain. 2GD usa los bigramas de inicio y fin.
  - El modelo se guarda en `modelo_conf_estandar.pkl`, para no reusar el
    `modelo_conf.pkl` de pm4py.
  - RED (normalizada), CTD, freq_act y div_gap no cambian.
  - La parada temprana normaliza cada métrica por la del primer checkpoint de la misma
    corrida, así que no arrastra referencias calculadas con las métricas anteriores.
- **Dynamics y CVAE no se reentrenan:** Dynamics usa su modelo publicado, y la parada
  temprana de CVAE usa su propia pérdida de validación, no CONF.
- **Pruebas:** 78 de 78. Además, `seleccion.metricas` de la validación contra sí misma da
  0 en todas las métricas, en RE y en PE.

**Reentreno de RULE-GAN** (pipeline en serie: entrenar, generar 5 corridas y evaluar):
- **PE** (`modelos/PurchasingExample/20261128_215253`). Paró por paciencia en la
  iteración 4.101, con el mejor checkpoint en la 3.101: lo mismo que con la CONF de
  pm4py (29.16).
  - El entrenamiento es determinista: los checkpoints 3.101 y 4.101 son idénticos byte a
    byte (mismo md5) a los del modelo anterior.
  - Como también se elige el mismo checkpoint, los logs generados y todas sus métricas
    salvo la plausibilidad coinciden con 29.17.
  - Tiempo: 2.626,9 s (antes 2.276,3 s). La evaluación de los checkpoints pasó de 293 s a
    326 s; el resto de la diferencia es variación del equipo, con el mismo cómputo.
- **RE** (`modelos/RunningExample/20261128_223704`). Es el primer modelo de RE con G08 y
  parada temprana. Las corridas evaluadas en 29.17 venían de `20261127_180201`,
  entrenado antes de 29.14 y 29.15.
  - Paró por paciencia en la iteración 2.001, con el mejor checkpoint en la 1.001.
    Tiempo: 198,5 s.
  - El cambio de resultados mezcla G08, la parada temprana y la selección nueva; no se
    pueden separar.

**PE con r1, plausibilidad con el modelo de 202 restricciones:**

| Métrica | Train filtrado | Dynamics | RULE-GAN | CVAE | CVAE + rechazo |
|---|---|---|---|---|---|
| CONF | 0,999 | 0,843 | 0,978 | 0,996 | 0,996 |
| CONF_nuevas | — | 0,843 | 0,974 | 0,993 | 0,993 |
| Plausibilidad estricta | 0,926 | 0,051 | 0,166 | 0,491 | 0,485 |
| Novedad válida | 0 | 0,051 | 0,024 | 0,006 | 0,006 |

- **Trazas que violan alguna notchainsuccession** (Dynamics / RULE-GAN / CVAE):
  0,859 / 0,768 / 0,509. Con el modelo de 181 restricciones eran 0,758 / 0,261 / 0,022.
- **Trazas que violan alguna restricción:** 0,949 / 0,834 / 0,509. En el test que
  cumple r1, 0,081, todas por atmost1.
- **La novedad válida de CVAE baja de 0,465 a 0,006:** sus trazas nuevas eran casi todas
  repeticiones inmediatas de Amend RfQ y Analyze RfQ (29.17).

**RE con r1, RULE-GAN con el modelo nuevo** (los demás enfoques no cambian salvo la
plausibilidad, que ahora usa 40 restricciones):

| Métrica | Dynamics | RULE-GAN 29.17 | RULE-GAN 29.18 | CVAE | CVAE + rechazo |
|---|---|---|---|---|---|
| RED (h) | 0,500 | 0,521 | 0,480 | 0,458 | 0,454 |
| RED_norm | 0,063 | 0,130 | 0,020 | 0,102 | 0,102 |
| CTD (h) | 1,163 | 1,140 | 1,105 | 1,301 | 1,279 |
| 2GD | 0,343 | 0,173 | 0,013 | 0,004 | 0,002 |
| freq_act | 0,214 | 0,036 | 0,011 | 0,002 | 0,002 |
| Trazas nuevas | 0,865 | 0,544 | 0,067 | 0,017 | 0,011 |
| CONF | 0,806 | 0,910 | 0,996 | 0,999 | 0,999 |
| CONF_nuevas | 0,776 | 0,835 | 0,943 | 0,952 | 0,922 |
| Plausibilidad estricta | 0,135 | 0,456 | 0,933 | 0,989 | 0,989 |
| Rol-actividad | 0,731 | 0,910 | 0,997 | — | — |
| Novedad válida | 0 | 0 | 0 | 0 | 0 |
| Damerau-Levenshtein (ref. 0) | 0,205 | 0,151 | 0,025 | 0,007 | 0,005 |
| Intentos por traza | 1,065 | 3,621 | 4,551 | 1,000 | 1,006 |

- La columna RULE-GAN 29.17 usa el modelo de 35 restricciones, así que su CONF y su
  estricta no son directamente comparables con las de 29.18.

### 29.19 PE y RE con el tamaño del test y la proporción del training (metodología de CVAE) (2026-11-30)

**Pedido del usuario.** Volver a ejecutar PE y RE con logs generados del mismo tamaño que
el test y con el conditional ratio del training, siguiendo la metodología de evaluación de
CVAE.

**Metodología de Graziosi et al. (verificada en el texto, arXiv 2411.02131):**
- Sec. V-B: 10 logs por modelo; "Each generated log contains the same number of traces as
  the corresponding test set"; "... to reproduce the same conditional ratio found in the
  training log".
- Sec. V-C: RED, CTD y 2GD contra el test. Sec. VI: también por separado en los dos
  subconjuntos (por etiqueta).
- Sec. V-D, cota train_log: train + validación en cuatro bloques cronológicos del tamaño
  del test.
- Tabla IV: proporción recalculada a posteriori. En sus logs, training y test difieren a lo
  sumo en 3,3 puntos.

**Aplicación:**

| | PE | RE |
|---|---|---|
| Trazas por log (test) | 101 | 107 |
| Proporción pedida (subtrain) | 314/406 = 77,3% → 78 trazas | 78/346 = 22,5% → 24 trazas |
| Proporción del test | 37/101 = 36,6% | 16/107 = 15,0% |
| Variantes del test (en el train) | 27 (24) | 3 (3) |
| Bloques de train_log | 5 | 4 |

- Su "training" no incluye la validación, así que equivale a nuestro subtrain.
- No se reentrenó nada. Modelos: RULE-GAN `20261128_215253` (PE) y `20261128_223704` (RE),
  los CVAE de r1 y los publicados de Dynamics.
- **Código:**
  - `experimentos/proporcion.py`, y `--proporcion-train` en los tres generadores. Las
    corridas quedan en `<regla>_ptrain[_rechazo]/`.
  - `experimentos/evaluar_proporcion.py`.
  - `compute_ctd_1h` y `compute_2gd(conteos=True)` en `evaluacion/metrics.py`.
- **Dynamics.** Con la variante con regla, en RE cumplieron los 570 intentos de 29.18, así
  que no puede generar trazas que no cumplen. Las que cumplen salen de esa variante y las
  que no, del mismo LSTM sin regla (`Random Choice`).
  - En este modo se quitan los marcadores start/end antes de evaluar la regla y se
    descartan las trazas vacías.
  - La generación para cuando cada clase llega a su meta. Antes contaba el total, y con
    procesos en paralelo cortaba antes de completar la otra clase. Con 100% no cambia.
- **CONF** se sigue minando del train y no del log completo (29.17).

**Verificaciones:**
- RED y CTD coinciden con `log_distance_measures` en los cuatro enfoques y los dos logs
  (corrida 1). 2GD también en PE.
- En RE, 2GD coincide si los eventos con el mismo inicio se ordenan igual: el paquete los
  ordena por fin y nosotros respetamos el orden del archivo. C y D empiezan a la vez en 30
  de 107 trazas del test.
- **r1 en RE depende de ese orden.** Cumplen 78/21/16 (subtrain/val/test) con el orden del
  archivo y 124/36/34 ordenando los empates por fin.
- Los 80 logs tienen el tamaño del test y la proporción pedida, salvo CVAE sin rechazo en
  PE (75 a 78 de 101).
- El escenario del 100% no cambia: la corrida 1 de RULE-GAN, CVAE y CVAE + rechazo en PE
  sale idéntica. Pruebas: 80 de 80.

**Resultados** (media de 10 logs; desviaciones en `resumen.csv`):

| | Métrica | train_log | Dynamics | RULE-GAN | CVAE | CVAE + rechazo |
|---|---|---|---|---|---|---|
| PE, completo | RED (h) | 510,5 | 876,5 | 645,2 | 546,9 | 544,5 |
| | CTD (h) | 401,0 | 735,0 | 486,4 | 543,1 | 534,9 |
| | 2GD | 0,250 | 0,583 | 0,369 | 0,329 | 0,328 |
| | RED normalizada | 0,062 | 0,133 | 0,077 | 0,088 | 0,089 |
| | freq_act | 0,136 | 0,193 | 0,205 | 0,148 | 0,147 |
| PE, cumplen | 2GD (proporciones) | 0,064 | 0,603 | 0,270 | 0,150 | 0,150 |
| | CTD (h) | 1.067,4 | 1.661,2 | 1.239,0 | 1.096,1 | 1.095,2 |
| PE, no cumplen | 2GD (proporciones) | 0,186 | 0,183 | 0,643 | 0,324 | 0,317 |
| | CTD (h) | 95,4 | 202,7 | 166,5 | 215,9 | 244,4 |
| PE | Plausibilidad estricta | 0,941 | 0,207 | 0,204 | 0,464 | 0,455 |
| | Trazas nuevas | 0 | 0,843 | 0,825 | 0,549 | 0,550 |
| | Damerau-Levenshtein (test 0,595) | 0,444 | 0,724 | 0,484 | 0,380 | 0,381 |
| | Variantes por traza (test 0,267) | 0,323 | 0,858 | 0,789 | 0,309 | 0,310 |
| RE, completo | RED (h) | 0,333 | 0,319 | 0,294 | 0,280 | 0,280 |
| | CTD (h) | 1,161 | 0,617 | 0,586 | 0,644 | 0,644 |
| | 2GD | 0,032 | 0,170 | 0,031 | 0,040 | 0,040 |
| | RED normalizada | 0,017 | 0,067 | 0,014 | 0,118 | 0,118 |
| | freq_act | 0,020 | 0,091 | 0,020 | 0,023 | 0,023 |
| RE, cumplen | 2GD (proporciones) | 0 | 0,338 | 0,011 | 0,002 | 0,002 |
| RE, no cumplen | 2GD (proporciones) | 0,013 | 0,137 | 0,014 | 0,052 | 0,052 |
| RE | Plausibilidad estricta | 1,000 | 0,625 | 0,974 | 0,991 | 0,991 |
| | Trazas nuevas | 0 | 0,375 | 0,026 | 0,009 | 0,009 |

**Hallazgos:**
1. **En PE, la distancia al test completo mide sobre todo la diferencia de proporción.**
   - Un generador perfecto por clase, con la proporción del training, sacaría 2GD 0,285,
     CTD 594 h, RED 171 h y freq_act 0,120 (`efecto_proporcion.csv`).
   - En RE: 2GD 0,026 y CTD 0,08 h.
2. **Control.**
   - CVAE cumple cuando se le pide en 98,8% (PE) y 100% (RE), y no cumple cuando no se le
     pide en 100%.
   - Sin descartar, RULE-GAN cumple r1 en 60,2% en PE (subtrain 77,3%) y 23,2% en RE
     (22,5%).
3. **Las trazas de RULE-GAN que no cumplen en PE.** Tienen 11,7 actividades de media
   (reales: 4,5 en train y 3,5 en test), 25% pasa por Choose best option (reales: 0%) y
   23% termina en Pay Invoice.
4. **En PE, cumplir r1 equivale a terminar la compra.** Las 413 trazas que cumplen terminan
   en Pay Invoice, y las 195 que no, en Analyze RfQ o Analyze Purchase Requisition. El
   cumplimiento baja de 90% en el primer decil de inicio a 23% en el último; no se estudió
   la causa.
5. **Novedad validada 0 en todos.** En RE no puede dar otra cosa, porque las 3 variantes
   del test están en el train. En PE solo 3 de 27 no están.
6. **Variantes por traza depende del tamaño del log.** Con submuestras de 37 trazas, en el
   escenario del 100% de PE: CVAE 0,336 y RULE-GAN 0,831 (referencia 0,486), contra 0,196
   y 0,752 con 101 trazas. Aquí los tamaños son iguales y se puede comparar.
