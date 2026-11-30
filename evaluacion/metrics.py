"""
Metricas de evaluacion para logs de simulacion de procesos de negocio (BPS).
Basadas en: Graziosi et al. (2024) "Generating the traces you need: A conditional
generative model for process mining data". arXiv:2411.02131

Graziosi et al. toman RED, CTD y 2GD de Chapela-Campa et al. (BPM 2023), implementadas
en el paquete log_distance_measures 2.0.0 (el que usa CVAE en
experimentos/cvae/repo/evaluation/compute_log_distance_measure.py).

Metricas implementadas
----------------------
RED       - compute_red_horas : Wasserstein-1 entre las horas (enteras) transcurridas desde
                                el inicio del caso hasta el inicio de cada evento.
                                Es la RED de log_distance_measures. En horas.
RED norm. - compute_red       : Wasserstein-1 entre las posiciones relativas de los inicios
                                de los eventos dentro del ciclo de su traza, en [0, 1].
CTD       - compute_ctd       : Wasserstein-1 entre tiempos de ciclo, en segundos
                                (log_distance_measures usa bins de 1 h; la diferencia
                                es menor que 1 h).
2GD       - compute_2gd       : distancia de variacion total entre las distribuciones de
                                bigramas; con bordes=True agrega los bigramas de inicio y
                                fin de traza, como log_distance_measures. A diferencia de
                                ese paquete, compara proporciones y no conteos, para que
                                el tamano de los logs no cuente.
CONF      - compute_conf      : promedio por traza de la fraccion de restricciones DECLARE
                                (minadas con soporte por traza >= 0.9) que la traza cumple.

Convencion de distancias
------------------------
RED       : horas, menor es mejor
RED norm. : valor en [0, 1], menor es mejor
CTD       : segundos, menor es mejor
2GD       : valor en [0, 1], menor es mejor
CONF      : valor en [0, 1], MAYOR es mejor
"""

import configparser
import warnings
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import wasserstein_distance as _scipy_emd
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False
    warnings.warn(
        "scipy no esta disponible. Se usara una aproximacion del EMD.",
        ImportWarning,
        stacklevel=2,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Normalizacion de columnas
# ─────────────────────────────────────────────────────────────────────────────

_ALIASES: Dict[str, List[str]] = {
    "caseid": ["caseid", "case_id", "case:concept:name", "Case ID", "CaseID", "case"],
    "task":   ["task", "activity", "concept:name", "Activity", "Task"],
    "start_timestamp": ["start_timestamp", "start_time", "StartTimestamp"],
    "end_timestamp":   ["end_timestamp", "end_time", "EndTimestamp", "CompleteTimestamp"],
}


def _find_col(df: pd.DataFrame, target: str) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for alias in _ALIASES[target]:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def load_log(path: str) -> pd.DataFrame:
    """
    Carga un CSV de log de eventos y normaliza los nombres de columnas a:
    caseid, task, start_timestamp, end_timestamp.

    Acepta .csv y .csv.gz. Timestamps con zona horaria se convierten a UTC naive.
    """
    df = pd.read_csv(path, compression="infer")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    rename = {}
    for target in ("caseid", "task", "start_timestamp", "end_timestamp"):
        src = _find_col(df, target)
        if src and src != target:
            rename[src] = target
    df = df.rename(columns=rename)

    # pandas >= 2 infiere el formato del primer valor y deja en NaT los que no lo
    # siguen (p.ej. timestamps sin fraccion de segundo mezclados con otros que la
    # tienen); ISO8601 acepta las dos formas. pandas 1.x parsea cada valor por separado.
    formato = {"format": "ISO8601"} if int(pd.__version__.split(".")[0]) >= 2 else {}
    for col in ("start_timestamp", "end_timestamp"):
        if col in df.columns:
            nulos = int(df[col].isna().sum())
            s = pd.to_datetime(df[col], errors="coerce", utc=True, **formato)
            if int(s.isna().sum()) > nulos:
                warnings.warn(f"load_log: {int(s.isna().sum()) - nulos} valores de {col} "
                              f"no se pudieron leer como fecha ({path})")
            df[col] = s.dt.tz_convert(None)

    missing = [c for c in ("caseid", "task") if c not in df.columns]
    if missing:
        raise ValueError(
            f"No se encontraron columnas requeridas: {missing}. "
            f"Columnas disponibles: {list(df.columns)}"
        )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Utilidad: Earth Mover's Distance 1D
# ─────────────────────────────────────────────────────────────────────────────

def _emd_continuous(u: np.ndarray, v: np.ndarray) -> float:
    """
    EMD (Wasserstein-1) entre dos muestras de distribuciones continuas.
    Resultado en las mismas unidades que los valores de entrada.
    """
    if len(u) == 0 or len(v) == 0:
        return float("nan")
    if _HAS_SCIPY:
        return float(_scipy_emd(u, v))
    # Fallback: area entre CDFs en grilla comun
    n = max(len(u), len(v))
    grid = np.linspace(0, 1, n)
    u_i = np.interp(grid, np.linspace(0, 1, len(u)), np.sort(u))
    v_i = np.interp(grid, np.linspace(0, 1, len(v)), np.sort(v))
    return float(np.mean(np.abs(u_i - v_i)))


def _emd_discrete(p: np.ndarray, q: np.ndarray) -> float:
    """
    EMD con coste unitario entre categorias = Total Variation Distance.
    Resultado en [0, 1]: 0 = distribuciones identicas, 1 = maxima diferencia.
    Equivalente al EMD de Wasserstein-1 cuando la distancia entre cualquier par
    de categorias distintas es 1.
    """
    return float(0.5 * np.sum(np.abs(p - q)))


# ─────────────────────────────────────────────────────────────────────────────
# Extraccion de trazas como listas de tareas
# ─────────────────────────────────────────────────────────────────────────────

def _get_sorted_traces(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Devuelve un dict {case_id: [task1, task2, ...]} ordenado por start_timestamp.
    """
    sort_col = "start_timestamp" if "start_timestamp" in df.columns else "end_timestamp"
    traces: Dict[str, List[str]] = {}
    for case_id, grp in df.sort_values(["caseid", sort_col]).groupby("caseid", sort=False):
        traces[str(case_id)] = grp["task"].tolist()
    return traces


# ─────────────────────────────────────────────────────────────────────────────
# RED - Relative Event Distribution
# ─────────────────────────────────────────────────────────────────────────────

def compute_red_horas(df_ref: pd.DataFrame, df_sim: pd.DataFrame) -> float:
    """
    Relative Event Distribution (RED) de Chapela-Campa et al. (BPM 2023), igual que
    log_distance_measures.relative_event_distribution_distance con
    discretize_type=START y discretize_event=discretize_to_hour (la configuracion de
    CVAE):

        offset(e) = floor((inicio(e) - inicio del caso) / 1 h)

    Se juntan los offsets de todos los eventos de cada log y se devuelve la distancia
    de Wasserstein-1 entre ambas muestras, en horas. Menor es mejor.
    """
    def _offsets(df: pd.DataFrame) -> np.ndarray:
        sort_col = "start_timestamp" if "start_timestamp" in df.columns else "end_timestamp"
        inicio = df.groupby("caseid")[sort_col].transform("min")
        horas = np.floor((df[sort_col] - inicio).dt.total_seconds().values / 3600.0)
        return horas[np.isfinite(horas)]

    return _emd_continuous(_offsets(df_ref), _offsets(df_sim))


def compute_red(df_ref: pd.DataFrame, df_sim: pd.DataFrame) -> float:
    """
    Relative Event Distribution normalizada por el ciclo (RED norm.).

    No es la RED de Chapela-Campa et al. (esa es compute_red_horas): aqui el tiempo
    de cada evento se divide por el ciclo de su traza, asi que no depende de cuanto
    dura la traza.

    Para cada evento dentro de cada traza, calcula en que porcentaje del
    tiempo de vida total de la traza ocurrio ese evento:

        pos_relativa = (timestamp_evento - inicio_traza) / (fin_traza - inicio_traza)

    El resultado es un valor en [0, 1]: 0 = al inicio de la traza, 1 = al final.

    Se recogen TODOS los porcentajes de TODOS los eventos de TODAS las trazas
    del log, se construye una distribucion y se aplica EMD (Wasserstein-1)
    para comparar la distribucion del log de referencia vs el simulado.

    Resultado en [0, 1] (menor = distribuciones de posicion relativa mas similares).

    Referencia: Graziosi et al. (2024), Sec. RED.
    """
    def _relative_positions(df: pd.DataFrame) -> np.ndarray:
        sort_col = "start_timestamp" if "start_timestamp" in df.columns else "end_timestamp"
        end_col  = "end_timestamp"   if "end_timestamp"   in df.columns else sort_col

        positions: List[float] = []
        for _, grp in df.groupby("caseid", sort=False):
            trace_start = grp[sort_col].min()
            trace_end   = grp[end_col].max()
            cycle_secs  = (trace_end - trace_start).total_seconds()

            if cycle_secs <= 0:
                # Traza de un unico instante: todos los eventos en posicion 0
                positions.extend([0.0] * len(grp))
                continue

            for ts in grp[sort_col]:
                rel = (ts - trace_start).total_seconds() / cycle_secs
                positions.append(float(np.clip(rel, 0.0, 1.0)))

        return np.array(positions, dtype=float)

    pos_ref = _relative_positions(df_ref)
    pos_sim = _relative_positions(df_sim)
    return _emd_continuous(pos_ref, pos_sim)


# ─────────────────────────────────────────────────────────────────────────────
# CTD - Cycle Time Distribution
# ─────────────────────────────────────────────────────────────────────────────

def compute_ctd(df_ref: pd.DataFrame, df_sim: pd.DataFrame) -> float:
    """
    Cycle Time Distribution (CTD).

    Calcula el tiempo de ciclo de cada traza:
        cycle_time = max(end_timestamp) - min(start_timestamp)

    Compara las distribuciones de tiempos de ciclo con EMD (Wasserstein-1).
    Resultado en segundos (menor = mas similar).

    Referencia: Graziosi et al. (2024), Sec. de metricas temporales.
    """
    def _cycle_times(df: pd.DataFrame) -> np.ndarray:
        g = df.groupby("caseid").agg(
            s=("start_timestamp", "min"),
            e=("end_timestamp", "max"),
        )
        ct = (g["e"] - g["s"]).dt.total_seconds().dropna()
        return ct.values

    ct_ref = _cycle_times(df_ref)
    ct_sim = _cycle_times(df_sim)
    return _emd_continuous(ct_ref, ct_sim)


def compute_ctd_1h(df_ref: pd.DataFrame, df_sim: pd.DataFrame) -> float:
    """
    CTD igual que log_distance_measures.cycle_time_distribution_distance con bin_size de
    1 h (la configuracion de CVAE): los ciclos se agrupan en horas enteras contadas desde
    el ciclo mas corto de los dos logs, y se devuelve Wasserstein-1 entre los grupos, en
    horas. Menor es mejor.
    """
    def _ciclos(df: pd.DataFrame) -> np.ndarray:
        g = df.groupby("caseid").agg(s=("start_timestamp", "min"), e=("end_timestamp", "max"))
        return (g["e"] - g["s"]).dt.total_seconds().dropna().values

    ref, sim = _ciclos(df_ref), _ciclos(df_sim)
    if len(ref) == 0 or len(sim) == 0:
        return float("nan")
    minimo = min(ref.min(), sim.min())
    return _emd_continuous(np.floor((ref - minimo) / 3600.0), np.floor((sim - minimo) / 3600.0))


# ─────────────────────────────────────────────────────────────────────────────
# 2GD - 2-Gram Distance
# ─────────────────────────────────────────────────────────────────────────────

_INICIO, _FIN = "\x00inicio\x00", "\x00fin\x00"   # no pueden coincidir con una actividad


def compute_2gd(df_ref: pd.DataFrame, df_sim: pd.DataFrame, bordes: bool = False,
                conteos: bool = False) -> float:
    """
    2-Gram Distance (2GD).

    Extrae bigramas (pares de actividades consecutivas) de cada traza,
    construye distribuciones de probabilidad y aplica EMD con coste unitario
    entre categorias (= Total Variation Distance).

    bordes=True agrega a cada traza un bigrama de inicio (inicio, primera actividad)
    y uno de fin (ultima actividad, fin), como _compute_n_grams de
    log_distance_measures (relleno de n - 1 marcas). Sin bordes, una traza que
    termina en una actividad equivocada solo pierde el bigrama que le falta.

    conteos=True compara conteos y no proporciones: suma de |diferencias| / (total 1 +
    total 2), la definicion exacta de log_distance_measures (con bordes=True). Solo tiene
    sentido con logs del mismo numero de trazas: si no, mide el tamano.

    Resultado en [0, 1]: 0 = distribuciones identicas, 1 = maxima diferencia.

    Referencia: Graziosi et al. (2024), Sec. de metricas flujo de control.
    """
    def _bigram_dist(df: pd.DataFrame) -> Tuple[List, np.ndarray]:
        sort_col = "start_timestamp" if "start_timestamp" in df.columns else "end_timestamp"
        bg: Counter = Counter()
        for _, grp in df.sort_values(["caseid", sort_col]).groupby("caseid", sort=False):
            tasks = grp.sort_values(sort_col, kind="mergesort")["task"].tolist()
            if bordes:
                tasks = [_INICIO] + tasks + [_FIN]
            bg.update(zip(tasks[:-1], tasks[1:]))
        return bg

    bg_ref = _bigram_dist(df_ref)
    bg_sim = _bigram_dist(df_sim)

    all_keys = sorted(set(bg_ref) | set(bg_sim), key=str)
    if not all_keys:
        return 0.0

    v_ref = np.array([bg_ref.get(k, 0) for k in all_keys], dtype=float)
    v_sim = np.array([bg_sim.get(k, 0) for k in all_keys], dtype=float)

    if conteos:
        return float(np.abs(v_ref - v_sim).sum() / (v_ref.sum() + v_sim.sum()))

    p = v_ref / v_ref.sum() if v_ref.sum() > 0 else v_ref
    q = v_sim / v_sim.sum() if v_sim.sum() > 0 else v_sim

    return _emd_discrete(p, q)


# ─────────────────────────────────────────────────────────────────────────────
# CONF - Conformance Score
# Descubrimiento: MINERful (via modelo_declarativo_enriquecedio.py)
# Verificacion:   pm4py.conformance_declare
# ─────────────────────────────────────────────────────────────────────────────

import os as _os
import re as _re
import sys as _sys
from pathlib import Path as _Path

# Todos los tipos DECLARE disponibles (para CLI y validacion externa)
AVAILABLE_RULES: List[str] = [
    "existence", "absence", "exactly_one", "init", "end",
    "responded_existence", "coexistence", "response", "precedence",
    "succession", "altresponse", "altprecedence", "altsuccession",
    "chainresponse", "chainprecedence", "chainsuccession",
    "not_co_existence", "not_succession", "not_chainsuccession",
]

# Mapeo de nombres de templates MINERful → pm4py.
# Solo se incluyen los templates que pm4py.conformance_declare soporta
# (los templates "negativos" de MINERful como NotSuccession no estan soportados
# por pm4py 2.7.x y causan KeyError interno).
_MINERFUL_TO_PM4PY: Dict[str, str] = {
    "existence":           "existence",
    "absence":             "absence",
    "exactlyone":          "exactly_one",
    "exactly1":            "exactly_one",
    # atmost1 omitido: "at most 1" != "exactly 1" en pm4py; no hay equivalente directo
    "required":            "existence",
    "init":                "init",
    "respondedexistence":  "responded_existence",
    "coexistence":         "coexistence",
    "response":            "response",
    "precedence":          "precedence",
    "succession":          "succession",
    "alternateresponse":   "altresponse",
    "alternateprecedence": "altprecedence",
    "alternatesuccession": "altsuccession",
    "chainresponse":       "chainresponse",
    "chainprecedence":     "chainprecedence",
    "chainsuccession":     "chainsuccession",
    # Templates negativos de MINERful: NO mapeados (pm4py 2.7.x no los soporta)
    # "notsuccession", "notcoexistence", "notchainsuccession", etc. → omitidos
}

# NOTA (verificado 2026-08-03 con diagnostico_conf_por_regla.py — comparando,
# regla por regla, el Trace support de MINERful contra el que implicitamente
# mide pm4py al correr apply_list sobre el mismo log): usar las columnas
# 'Activation'/'Target' de MINERful tal cual, sin invertir nada, funciona
# perfecto para la familia Response (response, altresponse, chainresponse) y
# para coexistence (0% de desacuerdo empirico) — pero falla al 100% para TODA
# la familia Precedence (precedence, altprecedence, chainprecedence) y para
# succession/altsuccession/chainsuccession (que internamente combinan un check
# de response con uno de precedence, ver classic.py::__check_alt_succession).
#
# Causa: MINERful usa 'Activation' con un significado de "evento que dispara
# la verificacion" (runtime monitoring), no de "prerequisito". Para Response
# eso coincide con lo que pm4py espera en act_couple[0] (el evento anterior).
# Para Precedence, el evento que "dispara la verificacion retrospectiva" es el
# evento POSTERIOR (B, al ocurrir, dispara "¿ya paso A?") — asi que la columna
# 'Activation' de MINERful para Precedence contiene el evento posterior B, y
# 'Target' contiene el prerequisito A. pm4py en cambio siempre espera
# act_couple[0]=prerequisito, act_couple[1]=consecuente, para todas las
# plantillas binarias por igual (verificado contra el codigo fuente de pm4py:
# no hay inversion especial en pm4py mismo). Por eso hay que invertir
# Activation/Target nosotros, solo para la familia de precedencia — ver
# _PRECEDENCE_LINEAGE y _minerful_to_pm4py_model.
#
# Ejemplo real que expuso el bug (RunningExample, self-check de CONF):
# altprecedence con Activation='EVENT 7 END' (el evento FINAL del proceso),
# Target='EVENT 1 START' (el evento INICIAL) — leido tal cual sin invertir,
# pm4py interpreta "EVENT 1 START solo puede ocurrir si EVENT 7 END ya
# ocurrio", imposible por construccion → 100% de las trazas "violan" una
# regla que en realidad se cumple siempre.
_PRECEDENCE_LINEAGE: set = {
    "precedence", "altprecedence", "chainprecedence",
    "succession", "altsuccession", "chainsuccession",
}


def _df_to_xes_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte nuestro formato (caseid, task, start_timestamp, end_timestamp)
    al formato XES estandar que espera carga_df_to_format_xes.
    """
    ts_col = "start_timestamp" if "start_timestamp" in df.columns else "end_timestamp"
    df_xes = pd.DataFrame({
        "case:concept:name":    df["caseid"].astype(str),
        "concept:name":         df["task"].astype(str),
        "time:timestamp":       df[ts_col],
        "lifecycle:transition": "complete",
        "org:resource": (
            df["resource"].fillna("UNKNOWN").astype(str)
            if "resource" in df.columns else "UNKNOWN"
        ),
    })
    return df_xes.sort_values(["case:concept:name", "time:timestamp"]).reset_index(drop=True)


def _run_minerful(df_ref: pd.DataFrame, support_threshold: float) -> Optional[pd.DataFrame]:
    """
    Exporta df_ref a XES y ejecuta MINERful para descubrir reglas DECLARE.
    Retorna el DataFrame de reglas, o None si MINERful no esta disponible.
    """
    # Ubicar el directorio MINERful relativo a este archivo (evaluacion/metrics.py)
    minerful_dir = _Path(__file__).resolve().parent.parent / "MINERful"
    if not minerful_dir.exists():
        warnings.warn(f"Directorio MINERful no encontrado: {minerful_dir}")
        return None

    # Importar funciones de modelo_declarativo_enriquecedio.py
    if str(minerful_dir) not in _sys.path:
        _sys.path.insert(0, str(minerful_dir))
    try:
        from modelo_declarativo_enriquecedio import (
            carga_df_to_format_xes, ejecutar_minerful,
        )
    except ImportError as exc:
        warnings.warn(f"No se pudo importar modelo_declarativo_enriquecedio: {exc}")
        return None

    # Rutas absolutas para los archivos temporales (dentro del dir MINERful)
    xes_path = str(minerful_dir / "_conf_temp.xes")
    csv_path = str(minerful_dir / "_conf_temp.csv")
    original_cwd = _os.getcwd()

    try:
        # Convertir a formato XES y exportar
        carga_df_to_format_xes(_df_to_xes_cols(df_ref).copy(), xes_path)

        # MINERful.jar usa rutas relativas → cambiar al directorio donde esta el JAR
        _os.chdir(str(minerful_dir))

        # Pasamos umbrales muy bajos para obtener TODAS las reglas descubiertas
        # y filtrar nosotros por 'Trace support' (fraccion de trazas), que es la
        # definicion correcta para CONF segun el paper.
        # El parametro -s de MINERful filtra por 'Support' (por evento), NO por traza.
        rules_df = ejecutar_minerful(
            input_log=xes_path,
            output_csv=csv_path,
            support=0.0,
            confidence=0.0,
        )
        return rules_df

    except Exception as exc:
        warnings.warn(f"MINERful fallo: {exc}")
        return None
    finally:
        _os.chdir(original_cwd)
        for p in [xes_path, csv_path]:
            try:
                if _os.path.exists(p):
                    _os.remove(p)
            except Exception:
                pass


def _minerful_to_pm4py_model(rules_df: pd.DataFrame, support_threshold: float = 0.9) -> Dict:
    """
    Convierte el DataFrame de salida de MINERful al formato de modelo DECLARE
    que espera pm4py.conformance_declare:
        { template_name: { key: {'support': N, 'confidence': N} } }
    donde key es str (unaria) o tuple (binaria).

    Filtra por 'Trace support' (fraccion de TRAZAS satisfaciendo la regla),
    que es la definicion correcta segun el paper.
    MINERful distingue 'Support' (por evento) de 'Trace support' (por traza).
    """
    cols_lower = {c.lower().strip(): c for c in rules_df.columns}
    constraint_col    = cols_lower.get("constraint")
    activation_col    = cols_lower.get("activation")
    target_col        = cols_lower.get("target")
    trace_support_col = cols_lower.get("trace support")   # columna clave
    support_col       = cols_lower.get("support")         # fallback

    if constraint_col is None:
        warnings.warn("El CSV de MINERful no tiene columna 'Constraint'.")
        return {}
    if activation_col is None or target_col is None:
        warnings.warn(
            "El CSV de MINERful no tiene columnas 'Activation'/'Target' — "
            "se cae a parsear el string 'Constraint' por posicion (menos "
            "confiable para la familia Precedence, ver comentario arriba).")

    def _clean_activity(raw) -> str:
        # Celdas vacias de 'Activation' (plantillas unarias) llegan como NaN
        # (float) desde pandas — sin este chequeo, str(nan) == 'nan' (un
        # string NO vacio) y el codigo de mas abajo trata la regla como
        # binaria por error (bug confirmado con 'init' en el self-check).
        if pd.isna(raw):
            return ""
        s = str(raw).strip()
        if s.startswith('[') and s.endswith(']'):
            s = s[1:-1]
        return s.strip().strip("'\"").strip()

    model: Dict = {}

    for _, row in rules_df.iterrows():
        raw = str(row[constraint_col]).strip("'").strip()

        # Usar 'Trace support' si existe; si no, caer en 'Support'
        if trace_support_col:
            trace_sup = float(row[trace_support_col])
        elif support_col:
            trace_sup = float(row[support_col])
        else:
            trace_sup = 1.0

        # Filtrar por fraccion de trazas
        if trace_sup < support_threshold:
            continue

        m = _re.match(r"(\w+)\((.+)\)", raw)
        if not m:
            continue

        pm4py_tmpl = _MINERFUL_TO_PM4PY.get(m.group(1).lower())
        if pm4py_tmpl is None:
            continue

        counts = {
            "support":    int(round(trace_sup * 100)),
            "confidence": int(round(trace_sup * 100)),
        }

        if pm4py_tmpl not in model:
            model[pm4py_tmpl] = {}

        if activation_col is not None and target_col is not None:
            # Fuente de verdad: columnas Activation/Target de MINERful.
            activation = _clean_activity(row[activation_col])
            target     = _clean_activity(row[target_col])
            if not activation:
                # Plantillas unarias (existence, absence, init, end...): el
                # unico argumento relevante queda en Target.
                model[pm4py_tmpl][target] = counts
            elif pm4py_tmpl in _PRECEDENCE_LINEAGE:
                # Familia Precedence: la 'Activation' de MINERful es el
                # evento POSTERIOR (dispara la verificacion retrospectiva),
                # pero pm4py espera act_couple[0]=prerequisito. Invertir.
                model[pm4py_tmpl][(target, activation)] = counts
            else:
                model[pm4py_tmpl][(activation, target)] = counts
        else:
            # Fallback: orden posicional del string 'Constraint' (pm4py usa
            # orden uniforme act_couple[0]=activacion, act_couple[1]=target
            # para todas las plantillas binarias — sin inversion especial).
            args = [a.strip() for a in m.group(2).split(",")]
            if len(args) == 1:
                model[pm4py_tmpl][args[0]] = counts
            elif len(args) >= 2:
                model[pm4py_tmpl][(args[0], args[1])] = counts

    # pm4py 2.7.x requiere que las plantillas base existan en el modelo
    # cuando sus variantes alternas estan presentes (acceso interno a model['response'], etc.)
    _alt_deps = {
        "altresponse":   "response",
        "altprecedence": "precedence",
        "altsuccession": "succession",
    }
    for alt, base in _alt_deps.items():
        if alt in model and base not in model:
            model[base] = {}

    return model


# Plantillas de MINERful -> plantillas del verificador estandar (evaluacion/declare_estandar.py).
# MINERful separa las negativas por su activacion (NotResponse, NotPrecedence y NotSuccession;
# NotChainResponse, NotChainPrecedence y NotChainSuccession); con la semantica DECLARE cada
# grupo se cumple en las mismas trazas, asi que queda como una sola restriccion.
#
# Orden de los argumentos del string 'Constraint' (verificado en 29.17 comparando el
# 'Trace support' de MINERful con el soporte calculado en RE y PE): es el estandar,
# X(A, B) con A antes que B, salvo en la familia Succession, donde MINERful lo escribe
# al reves (con el orden invertido, AlternateSuccession, ChainSuccession y NotSuccession
# reproducen exactamente su soporte en RE). Es la misma inversion que hace
# _minerful_to_pm4py_model con las columnas Activation/Target.
#
# El 'Trace support' de MINERful no cuenta el cumplimiento vacio y sus negativas no
# siempre coinciden con la semantica DECLARE (en PE, NotSuccession(Amend RfQ, Analyze
# RfQ) tiene soporte 0,925 en MINERful y 0,6 con la semantica estandar). Por eso el
# modelo final se filtra con el soporte estandar sobre las trazas de referencia.
_INVERTIR_TEXTO = {"succession", "alternatesuccession", "chainsuccession", "notsuccession"}
_MINERFUL_A_ESTANDAR: Dict[str, str] = {
    "participation": "existence", "existence": "existence", "atleast1": "existence",
    "absence": "absence", "atmost1": "atmost1", "absence2": "atmost1",
    "exactly1": "exactly_one", "exactlyone": "exactly_one",
    "init": "init", "end": "end",
    "respondedexistence": "responded_existence", "coexistence": "coexistence",
    "notcoexistence": "noncoexistence",
    "response": "response", "precedence": "precedence", "succession": "succession",
    "alternateresponse": "altresponse", "alternateprecedence": "altprecedence",
    "alternatesuccession": "altsuccession",
    "chainresponse": "chainresponse", "chainprecedence": "chainprecedence",
    "chainsuccession": "chainsuccession",
    "notsuccession": "notsuccession", "notresponse": "notsuccession",
    "notprecedence": "notsuccession",
    "notchainsuccession": "notchainsuccession", "notchainresponse": "notchainsuccession",
    "notchainprecedence": "notchainsuccession",
}


def _minerful_a_modelo_estandar(rules_df: pd.DataFrame, support_threshold: float,
                                actividades, trazas_ref: Optional[List[List[str]]] = None) -> Dict:
    """
    Modelo {plantilla: {clave: conteos}} para el verificador estandar.

    MINERful propone las candidatas: todas sus restricciones con 'Trace support' >=
    support_threshold, de cualquier plantilla que el verificador conozca. Si se pasan
    las trazas de referencia (trazas_ref), se agregan las candidatas
    NotChainSuccession(a, a) de cada actividad (MINERful no las propone) y se conservan
    solo las que cumple al menos support_threshold de ellas con la semantica estandar
    (con cumplimiento vacio), que es la misma con la que despues se mide.

    Los nombres se leen del string 'Constraint' y se resuelven contra las actividades
    del log: MINERful quita los apostrofos ("Supplier's" sale como "Suppliers").
    Las restricciones con una plantilla desconocida o un nombre que no se resuelve se
    descartan con un aviso.
    """
    def _clave(x: str) -> str:
        return _re.sub(r"['\"\[\]]", "", str(x)).strip()

    nombres = {_clave(a): str(a) for a in actividades}
    cols = {c.lower().strip(): c for c in rules_df.columns}
    soporte = cols.get("trace support") or cols.get("support")
    modelo: Dict = {}
    sin_plantilla, sin_nombre = Counter(), []
    for _, fila in rules_df.iterrows():
        sop = float(fila[soporte]) if soporte else 1.0
        if sop < support_threshold:
            continue
        texto = str(fila[cols["constraint"]]).strip().strip("'\"").strip()
        m = _re.match(r"^(\w+)\((.*)\)$", texto)
        if not m:
            continue
        nombre_mf, args = m.group(1), m.group(2)
        conteo = _re.match(r"^(atleast|atmost)(\d+)$", nombre_mf.lower())
        plantilla = _MINERFUL_A_ESTANDAR.get(nombre_mf.lower())
        if plantilla is None and conteo and int(conteo.group(2)) >= 2:
            plantilla = nombre_mf.lower()
        if plantilla is None:
            sin_plantilla[nombre_mf] += 1
            continue
        conteos = {"support": int(round(sop * 100)), "confidence": int(round(sop * 100))}
        if _clave(args) in nombres:                       # unaria
            modelo.setdefault(plantilla, {})[nombres[_clave(args)]] = conteos
            continue
        par = None
        for k in [i for i, ch in enumerate(args) if ch == ","]:
            izq, der = _clave(args[:k]), _clave(args[k + 1:])
            if izq in nombres and der in nombres:
                par = (nombres[izq], nombres[der])
                break
        if par is None:
            sin_nombre.append(texto)
            continue
        if nombre_mf.lower() in _INVERTIR_TEXTO:
            par = par[::-1]
        modelo.setdefault(plantilla, {})[par] = conteos
    if sin_plantilla:
        warnings.warn(f"Plantillas de MINERful sin verificador (descartadas): {dict(sin_plantilla)}")
    if sin_nombre:
        warnings.warn(f"{len(sin_nombre)} restricciones con actividades que no se resuelven "
                      f"(descartadas), p.ej. {sin_nombre[:3]}")
    if trazas_ref:
        try:
            from evaluacion.declare_estandar import cumple
        except ImportError:
            from declare_estandar import cumple
        # MINERful no propone restricciones de una actividad consigo misma. Se agrega como
        # candidata NotChainSuccession(a, a) (a nunca va seguida inmediatamente de a) para
        # cada actividad; pasa por el mismo filtro de soporte que las demas.
        for a in nombres.values():
            sop = sum(cumple("notchainsuccession", (a, a), t) for t in trazas_ref) / len(trazas_ref)
            if sop >= support_threshold:
                modelo.setdefault("notchainsuccession", {})[(a, a)] = {
                    "support": int(round(sop * 100)), "confidence": int(round(sop * 100))}
        quitadas = Counter()
        for plantilla, claves in list(modelo.items()):
            for c in list(claves):
                soporte_std = sum(cumple(plantilla, c, t) for t in trazas_ref) / len(trazas_ref)
                if soporte_std < support_threshold:
                    del claves[c]
                    quitadas[plantilla] += 1
            if not claves:
                del modelo[plantilla]
        if quitadas:
            warnings.warn(f"Restricciones de MINERful que menos de {support_threshold:.0%} de las "
                          f"trazas cumple con la semantica estandar (descartadas): {dict(quitadas)}")
    return modelo


def discover_conf_model(
    df_ref: pd.DataFrame, support_threshold: float = 0.9, plantillas: str = "pm4py"
) -> Tuple[Dict, List[str]]:
    """
    Fase 1 del pipeline CONF: descubre el modelo DECLARE con MINERful.

    plantillas:
      "pm4py" : solo las plantillas que pm4py 2.7 sabe chequear (comportamiento original;
                lo usan GENESIS y la seleccion de RULE-GAN).
      "todas" : todas las de MINERful con soporte por traza >= support_threshold
                (incluye end, atmost1 y las negativas). Requiere el verificador
                estandar (compute_conf con verificador="estandar").

    Retorna (modelo, constraint_strings) donde:
      modelo             : dict {plantilla: {clave: conteos}}
      constraint_strings : lista de strings de restricciones (para el reporte)

    Usa MINERful si esta disponible; de lo contrario retorna ({}, []).
    """
    rules_df = _run_minerful(df_ref, support_threshold)

    if rules_df is None or rules_df.empty:
        warnings.warn(
            "MINERful no genero reglas. CONF no estara disponible."
        )
        return {}, []

    if plantillas == "todas":
        pm4py_model = _minerful_a_modelo_estandar(
            rules_df, support_threshold, df_ref["task"].dropna().unique(),
            trazas_ref=list(_get_sorted_traces(df_ref).values()))
    elif plantillas == "pm4py":
        pm4py_model = _minerful_to_pm4py_model(rules_df, support_threshold=support_threshold)
    else:
        raise ValueError(f"plantillas debe ser 'pm4py' o 'todas', no {plantillas!r}")

    # Reconstruir strings de las restricciones efectivamente mapeadas al modelo pm4py
    constraint_strings: List[str] = []
    for tmpl, cdict in pm4py_model.items():
        for key in cdict:
            if isinstance(key, tuple):
                constraint_strings.append(f"{tmpl}({key[0]}, {key[1]})")
            else:
                constraint_strings.append(f"{tmpl}({key})")

    return pm4py_model, constraint_strings


def compute_conf(
    df_ref: pd.DataFrame,
    df_sim: pd.DataFrame,
    support_threshold: float = 0.9,
    cached_model: Optional[Dict] = None,
    verificador: str = "pm4py",
) -> Tuple[float, List[str]]:
    """
    Conformance Score (CONF).

    verificador:
      "pm4py"    : pm4py 2.7 apply_list (comportamiento original; lo usan GENESIS y la
                   seleccion de RULE-GAN). Tiene los defectos descritos en
                   evaluacion/declare_estandar.py.
      "estandar" : semantica DECLARE estandar (evaluacion/declare_estandar.py). Si no se
                   pasa cached_model, el modelo se mina con plantillas="todas".

    Pipeline:
    1. Descubrimiento: MINERful descubre restricciones DECLARE del log de
       referencia con soporte >= support_threshold.
    2. Conformance:    pm4py.conformance_declare verifica cada traza del log
       simulado contra esas restricciones.
    3. Score final:    promedio de dev_fitness por traza (0-1, MAYOR es mejor).

    Parametros
    ----------
    df_ref            : log de referencia (origen de las reglas DECLARE)
    df_sim            : log a evaluar
    support_threshold : umbral de soporte para MINERful (default 0.90)
    cached_model      : modelo pm4py pre-calculado (evita re-ejecutar MINERful
                        en evaluaciones por lote; obtenerlo con discover_conf_model)

    Retorna
    -------
    (conf_score, constraint_strings)
      conf_score         : float en [0,1]
      constraint_strings : lista de restricciones DECLARE usadas (para n_rules)
    """
    import pm4py

    if verificador not in ("pm4py", "estandar"):
        raise ValueError(f"verificador debe ser 'pm4py' o 'estandar', no {verificador!r}")

    # Fase 1: obtener el modelo
    if cached_model is None:
        cached_model, constraint_strings = discover_conf_model(
            df_ref, support_threshold,
            plantillas="todas" if verificador == "estandar" else "pm4py")
    else:
        # Si el modelo ya esta cacheado, reconstruir los strings solo para el reporte
        constraint_strings = []
        for tmpl, cdict in cached_model.items():
            for key in cdict:
                if isinstance(key, tuple):
                    constraint_strings.append(f"{tmpl}({key[0]}, {key[1]})")
                else:
                    constraint_strings.append(f"{tmpl}({key})")

    if not cached_model:
        return float("nan"), []

    # Fase 2: proyectar df_sim en trazas de actividades, agrupando por caseid
    # en orden de timestamp para cada caso.
    # NO se usa pm4py.conformance_declare directamente con DataFrame porque
    # project_on_event_attribute ordena los case IDs lexicograficamente (bug
    # con IDs numericos: '1','10','11',...,'2') mezclando trazas de distintos casos.
    ts_col = "start_timestamp" if "start_timestamp" in df_sim.columns else "end_timestamp"
    projected_log: List[List[str]] = []
    for _, grp in df_sim.sort_values(["caseid", ts_col]).groupby("caseid", sort=False):
        projected_log.append(grp.sort_values(ts_col, kind="mergesort")["task"].tolist())

    # Fase 3: conformance checking (pm4py apply_list a nivel bajo, o el verificador estandar)
    try:
        if verificador == "estandar":
            try:
                from evaluacion.declare_estandar import apply_list
            except ImportError:
                from declare_estandar import apply_list
        else:
            from pm4py.algo.conformance.declare.variants.classic import apply_list
        results = apply_list(projected_log, cached_model)
        conf_score = float(np.mean([r.get("dev_fitness", 0.0) for r in results]))
        return conf_score, constraint_strings

    except Exception as exc:
        warnings.warn(f"pm4py conformance_declare fallo: {exc}")
        return float("nan"), constraint_strings


# Alias para compatibilidad con codigo existente
def mine_declare_rules(df: pd.DataFrame, support_threshold: float = 0.9) -> List[str]:
    """Alias: ejecuta discover_conf_model y retorna la lista de strings de restricciones."""
    _, constraint_strings = discover_conf_model(df, support_threshold)
    return constraint_strings


# ─────────────────────────────────────────────────────────────────────────────
# Parseo de rules.ini (para uso legacy / CONF manual)
# ─────────────────────────────────────────────────────────────────────────────

_OP_TO_RULE = {
    "+": "co_existence",
    "*": "response",
    "|": "precedence",
    "#": "succession",
    "-": "not_succession",
}


def parse_rules_ini(path: str) -> Tuple[str, str, Optional[str]]:
    """
    Lee un rules.ini y devuelve (tipo_regla, act_a, act_b).
    Compatible con el formato del proyecto (usado en traces_evaluation.py).
    """
    config = configparser.ConfigParser()
    config.read(path)
    raw   = config["RULES"]["path"]
    parts = [x.strip() for x in raw.split(">>")]

    if "^" in raw:
        rule = "absence"
    elif ">>" not in raw:
        rule = "existence"
    else:
        rule = "chain_response"
        for op, rtype in _OP_TO_RULE.items():
            if op in parts:
                rule = rtype
                break

    acts  = [p for p in parts if p not in set(_OP_TO_RULE) | {">>"}]
    act_a = acts[0] if acts else None
    act_b = acts[1] if len(acts) > 1 else None
    return rule, act_a, act_b
