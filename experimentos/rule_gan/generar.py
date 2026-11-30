"""
Genera logs con un modelo RULE-GAN entrenado, bajo una regla.

Usa la configuracion final, la misma en todos los logs (comentarios-cloud/CLOUD.md,
secciones 29.14 y 29.15): el mejor checkpoint de la parada temprana (el ultimo si el
modelo se entreno sin parada) y temperatura 0.5, con la misma decodificacion que la
seleccion (seleccion.generar_libre: corta en 'end', salta
'start', reescala duracion y espera). La regla se impone por rechazo: se genera la
traza completa y se guarda solo si cumple la regla (o si todavia faltan trazas que
no la cumplen, cuando la regla pide una proporcion menor a 1).

Para que la comparacion con Dynamics sea pareja:
  - genera tantas trazas como casos de test comunes (107 en RunningExample);
  - la proporcion pedida sale de la 'variation' de la regla (=1 -> 100% cumple);
  - el presupuesto es 10 veces el numero de trazas pedidas (como Dynamics corregido);
  - la primera traza arranca en el inicio del test, como en Dynamics.

La regla se evalua con evaluacion.metricas_cambio.cumple_regla (evaluate_condition_list
sobre la secuencia de actividades), la misma semantica que usan las metricas.

Uso:
    python experimentos/rule_gan/generar.py --log RunningExample \
        --regla r1_directly_TaskB_TaskC --modelo <carpeta> --corridas 5

Cada corrida queda en experimentos/rule_gan/ejecuciones/<log>/<regla>/corrida_XX/:
    <log>.csv            caseid, task, user (= rol generado), start_timestamp, end_timestamp
    regla.ini, meta.json (incluye intentos, vacias y rechazadas)

Con --proporcion-train se pide la proporcion de cumplimiento del subtrain en vez de la
'variation' de la regla (experimentos/proporcion.py); queda en <regla>_ptrain/.
"""
import argparse
import datetime
import json
import os
import shutil
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
COMUN = RAIZ / "experimentos" / "comun"
from entrenar import TEMPERATURA  # noqa: E402  configuracion final (CLOUD.md 29.14)
PRESUPUESTO = 10


def _modelo(log: str, nombre: str = None) -> Path:
    base = AQUI / "modelos" / log
    if nombre:
        return base / nombre
    carpetas = [p for p in base.iterdir() if (p / "parameters" / "model_parameters.json").exists()]
    if not carpetas:
        sys.exit(f"[error] No hay modelos entrenados en {base}; correr entrenar.py")
    return max(carpetas, key=lambda p: p.name)


def _inicio_test(log: str):
    import pandas as pd
    df = pd.read_csv(COMUN / log / "log.csv")
    test = set((COMUN / log / "split" / "test_caseids.txt").read_text().split())
    df = df[df["caseid"].astype(str).isin(test)]
    return pd.to_datetime(df["start_timestamp"], utc=True).dt.tz_convert(None).min(), len(test)


def aceptacion(regla: dict, n: int, p_pedida: float):
    """Funcion de aceptacion con metas por clase: round(p * n) trazas que cumplen y el
    resto que no cumple (con p = 1, solo se aceptan las que cumplen)."""
    from evaluacion.metricas_cambio import cumple_regla
    meta_si = int(round(p_pedida * n))
    cuenta = {"si": 0, "no": 0}
    vistas = {"si": 0, "no": 0}       # trazas no vacias examinadas, aceptadas o no

    def acepta(tareas):
        if cumple_regla(tareas, regla):
            vistas["si"] += 1
            if cuenta["si"] < meta_si:
                cuenta["si"] += 1
                return True
            return False
        vistas["no"] += 1
        if cuenta["no"] < n - meta_si:
            cuenta["no"] += 1
            return True
        return False

    acepta.vistas = vistas
    return acepta


def generar(log: str, regla_id: str, corridas: int, semilla: int, modelo: str,
            epoca: int, temperatura: float, proporcion_train: bool = False) -> None:
    import seleccion as sel
    from support_modules import traces_evaluation as te

    carpeta = _modelo(log, modelo)
    ent_path = carpeta / "entrenamiento.json"
    entrenamiento = json.loads(ent_path.read_text(encoding="utf-8")) if ent_path.exists() else {}
    epoca = (epoca or entrenamiento.get("parada_temprana", {}).get("mejor_iteracion")
             or max(sel.epocas_disponibles(carpeta)))
    gen, mp = sel.cargar_generador(carpeta, epoca)
    ini = COMUN / log / "reglas" / f"{regla_id}.ini"
    regla = te.extract_rules(path=str(ini))
    p_pedida = regla["prop_variation"] if regla.get("variation") == "=" else None
    carpeta_regla = regla_id
    if proporcion_train:
        from experimentos import proporcion as pr
        p_pedida = pr.proporcion_entrenamiento(log, regla_id)["p"]
        carpeta_regla = regla_id + pr.SUFIJO
    if p_pedida is None:
        sys.exit("[error] La regla debe fijar la proporcion con 'variation = =p'")
    inicio_test, n_test = _inicio_test(log)

    for i in range(1, corridas + 1):
        sem = semilla + i - 1
        destino = AQUI / "ejecuciones" / log / carpeta_regla / f"corrida_{i:02d}"
        if destino.exists():
            shutil.rmtree(destino)
        destino.mkdir(parents=True)

        inicio = datetime.datetime.now()
        contadores = {}
        acepta = aceptacion(regla, n_test, p_pedida)
        df, _ = sel.generar_libre(gen, mp, n_test, temperatura, sem, inicio_test,
                                  presupuesto=PRESUPUESTO,
                                  acepta=acepta,
                                  contadores=contadores)
        segundos = round((datetime.datetime.now() - inicio).total_seconds(), 1)
        if df.empty:
            print(f"[aviso] {regla_id}: ninguna traza generada cumple la regla dentro del "
                  f"presupuesto de intentos (corrida {i}).")
        elif contadores["aceptadas"] < n_test:
            print(f"[aviso] {regla_id}: {contadores['aceptadas']} de {n_test} trazas dentro "
                  f"del presupuesto (corrida {i}).")
        df.to_csv(destino / f"{log}.csv", index=False)
        shutil.copy(ini, destino / "regla.ini")
        meta = {
            "enfoque": "rule_gan", "log": log, "regla": regla_id, "corrida": i,
            "semilla": sem, "modelo": carpeta.name, "epoca": epoca,
            "temperatura": temperatura, "conjunto_entrenamiento": entrenamiento.get("conjunto"),
            "segundos_entrenamiento": entrenamiento.get("segundos"),
            "p_pedida": p_pedida, "presupuesto": PRESUPUESTO,
            "inicio": inicio.isoformat(timespec="seconds"), "segundos": segundos,
            **contadores,
            "examinadas_cumplen": acepta.vistas["si"],
            "examinadas_no_cumplen": acepta.vistas["no"],
            "n_trazas": int(df["caseid"].nunique()) if len(df) else 0,
            "n_eventos": int(len(df)),
        }
        (destino / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[ok] {log} / {regla_id} / corrida {i}: {contadores} -> {destino}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--regla", required=True)
    ap.add_argument("--corridas", type=int, default=1)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--modelo", default=None, help="carpeta del modelo (por defecto, la mas reciente)")
    ap.add_argument("--epoca", type=int, default=None,
                    help="checkpoint (por defecto, el mejor de la parada temprana o el ultimo)")
    ap.add_argument("--temperatura", type=float, default=TEMPERATURA,
                    help=f"temperatura de muestreo (por defecto {TEMPERATURA}, la de la configuracion final)")
    ap.add_argument("--proporcion-train", action="store_true",
                    help="pedir la proporcion de cumplimiento del subtrain (metodologia de CVAE)")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.chdir(RAIZ)
    sys.path.insert(0, str(RAIZ))
    sys.path.insert(0, str(AQUI))
    generar(args.log, args.regla, args.corridas, args.semilla, args.modelo, args.epoca,
            args.temperatura, args.proporcion_train)
