"""
Escenario con la proporcion del entrenamiento (metodologia de CVAE, Graziosi et al.,
Sec. V-B): cada log generado tiene tantas trazas como el test y la misma proporcion de
trazas que cumplen la regla que el log con el que se entrena (subtrain, que equivale a su
'training': train sin la validacion).

Los generadores lo usan con --proporcion-train; sus corridas quedan en
<enfoque>/ejecuciones/<log>/<regla>_ptrain[_rechazo]/ y no tocan las del escenario
restrictivo.
"""
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
SUFIJO = "_ptrain"


def proporcion_entrenamiento(log: str, regla_id: str) -> dict:
    """{'cumplen', 'trazas', 'p', 'n_test', 'meta_cumplen'}: proporcion del subtrain que
    cumple la regla y cuantas de las n_test trazas generadas deben cumplirla."""
    for ruta in (str(RAIZ), str(AQUI)):
        if ruta not in sys.path:
            sys.path.append(ruta)
    import evaluar as ev
    from evaluacion.metricas_cambio import cumple_regla, trazas
    from support_modules import traces_evaluation as te
    regla = te.extract_rules(path=str(ev.COMUN / log / "reglas" / f"{regla_id}.ini"))
    sub = list(trazas(ev._comun(log, "subtrain")).values())
    cumplen = sum(cumple_regla(t, regla) for t in sub)
    n_test = len((ev.COMUN / log / "split" / "test_caseids.txt").read_text().split())
    p = cumplen / len(sub)
    return {"cumplen": cumplen, "trazas": len(sub), "p": p, "n_test": n_test,
            "meta_cumplen": int(round(p * n_test))}
