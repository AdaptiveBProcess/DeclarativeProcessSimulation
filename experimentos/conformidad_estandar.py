"""
Diagnostico de la conformidad DECLARE: compara pm4py 2.7.17
(pm4py.algo.conformance.declare.variants.classic.apply_list, la que usan CONF y la
plausibilidad de evaluar.py) con la semantica estandar de cada plantilla, sobre los
mismos logs y el mismo modelo (MINERful, soporte por traza >= 0.9 sobre el train).

Defectos de pm4py 2.7.17 que expone (comentarios-cloud/CLOUD.md, seccion 29.16):
  - chainresponse / chainprecedence / chainsuccession y las alternas se evaluan
    exigiendo que las apariciones de A y B alternen estrictamente (A B A B ...):
    A B C B cuenta como violacion de chainresponse(A, B);
  - __check_alt_response recorre model['response'] en vez de model['altresponse'];
    como el modelo agrega 'response' vacio cuando hay 'altresponse', nunca se evalua;
  - altprecedence(A, B) marca violacion si hay A sin B (deberia cumplirse en vacio).

No cambia evaluar.py: escribe una tabla aparte.

Uso:
    python experimentos/conformidad_estandar.py --log PurchasingExample \
        --regla r1_directly_ChooseBestOption_SettleConditions

Resultado: experimentos/resultados/<log>/<regla>/conformidad_estandar.csv
(una fila por enfoque y corrida: CONF, plausibilidad estricta y novedad valida con
pm4py y con la semantica estandar, y la tasa de violacion de cada restriccion).
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent


def _alt_response(t, a, b):
    """Cada a va seguido de un b, sin otro a antes de ese b."""
    pendiente = False
    for x in t:
        if x == a:
            if pendiente:
                return False
            pendiente = True
        elif x == b:
            pendiente = False
    return not pendiente


def _alt_precedence(t, a, b):
    """Cada b va precedido de un a, sin otro b entre medio."""
    hay_a = False
    for x in t:
        if x == b:
            if not hay_a:
                return False
            hay_a = False
        elif x == a:
            hay_a = True
    return True


def cumple(plantilla, clave, t) -> bool:
    """True si la traza t (lista de actividades) cumple la restriccion."""
    if plantilla == "absence":
        return clave not in t
    if plantilla == "existence":
        return clave in t
    if plantilla == "exactly_one":
        return t.count(clave) == 1
    if plantilla == "init":
        return len(t) > 0 and t[0] == clave
    a, b = clave
    ia = [i for i, x in enumerate(t) if x == a]
    ib = [i for i, x in enumerate(t) if x == b]
    resp = all(any(j > i for j in ib) for i in ia)
    prec = all(any(i < j for i in ia) for j in ib)
    cresp = all(i + 1 < len(t) and t[i + 1] == b for i in ia)
    cprec = all(j > 0 and t[j - 1] == a for j in ib)
    binarias = {
        "response": resp, "precedence": prec, "succession": resp and prec,
        "responded_existence": (not ia) or bool(ib), "coexistence": bool(ia) == bool(ib),
        "noncoexistence": not (ia and ib),
        "chainresponse": cresp, "chainprecedence": cprec, "chainsuccession": cresp and cprec,
        "altresponse": _alt_response(t, a, b), "altprecedence": _alt_precedence(t, a, b),
        "altsuccession": _alt_response(t, a, b) and _alt_precedence(t, a, b),
    }
    return binarias[plantilla]


def casos_minimos() -> None:
    """Casos conocidos de la semantica estandar (y lo que responde pm4py)."""
    from pm4py.algo.conformance.declare.variants.classic import apply_list
    casos = (("chainresponse", "ABCB", True), ("chainresponse", "ACB", False),
             ("altprecedence", "AABAB", True), ("altprecedence", "ABB", False),
             ("altprecedence", "AC", True), ("altresponse", "ABBAB", True),
             ("altresponse", "AAB", False), ("chainprecedence", "ABAB", True),
             ("chainprecedence", "CB", False))
    for plantilla, t, esperado in casos:
        assert cumple(plantilla, ("A", "B"), list(t)) == esperado, (plantilla, t)
        modelo = {plantilla: {("A", "B"): {"support": 100, "confidence": 100}}}
        if plantilla.startswith("alt"):
            modelo[plantilla[3:]] = {}           # como metricas_cambio._modelo_de
        pm = not apply_list([list(t)], modelo)[0]["deviations"]
        print(f"  {plantilla}({' '.join(t)}): estandar {esperado} | pm4py {pm}")


def evaluar(log: str, regla_id: str):
    import pandas as pd
    from pm4py.algo.conformance.declare.variants.classic import apply_list
    import evaluar as ev
    from evaluacion.metrics import discover_conf_model
    from evaluacion.metricas_cambio import (_iter_restricciones, cumple_regla,
                                            separar_por_regla, trazas)
    from support_modules import traces_evaluation as te

    regla = te.extract_rules(path=str(ev.COMUN / log / "reglas" / f"{regla_id}.ini"))
    train, test = ev._comun(log, "train"), ev._comun(log, "test")
    modelo, _ = discover_conf_model(train, 0.9)
    restr = [(p, c) for p, c, _ in _iter_restricciones(modelo)]
    vistas = set(trazas(train).values())
    logs = {"Train filtrado": [list(trazas(separar_por_regla(train, regla)[0]).values())],
            "Test que cumple": [list(trazas(separar_por_regla(test, regla)[0]).values())]}
    for nombre, (carpeta, sufijo) in ev.ENFOQUES.items():
        base = AQUI / carpeta / "ejecuciones" / log / (regla_id + sufijo)
        corridas = sorted(base.glob("corrida_*")) if base.exists() else []
        if corridas:
            logs[nombre] = [list(trazas(ev._log(c / f"{log}.csv")).values()) for c in corridas]

    filas = []
    for nombre, corridas in logs.items():
        for k, tr in enumerate(corridas, start=1):
            res = apply_list([list(t) for t in tr], modelo)
            sat = [[cumple(p, c, t) for p, c in restr] for t in tr]
            nueva_phi = [tuple(t) not in vistas and cumple_regla(tuple(t), regla) for t in tr]
            fila = {
                "enfoque": nombre, "corrida": k, "n_trazas": len(tr),
                "CONF_pm4py": sum(r["dev_fitness"] for r in res) / len(tr),
                "CONF_estandar": sum(sum(s) / len(s) for s in sat) / len(tr),
                "plaus_estricta_pm4py": sum(not r["deviations"] for r in res) / len(tr),
                "plaus_estricta_estandar": sum(all(s) for s in sat) / len(tr),
                "novedad_valida_pm4py": sum(n and not r["deviations"] for n, r in zip(nueva_phi, res)) / len(tr),
                "novedad_valida_estandar": sum(n and all(s) for n, s in zip(nueva_phi, sat)) / len(tr),
            }
            for j, (p, c) in enumerate(restr):
                fila[f"viola_pm4py | {p}{c}"] = sum(
                    any(d[0] == p and d[1] == c for d in r["deviations"]) for r in res) / len(tr)
                fila[f"viola_estandar | {p}{c}"] = sum(not s[j] for s in sat) / len(tr)
            filas.append(fila)
    return pd.DataFrame(filas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--regla", required=True)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(RAIZ)
    sys.path.insert(0, str(RAIZ))
    sys.path.insert(0, str(AQUI))
    import pandas as pd

    print("Casos minimos:")
    casos_minimos()
    d = evaluar(args.log, args.regla)
    salida = AQUI / "resultados" / args.log / args.regla / "conformidad_estandar.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(salida, index=False)

    g = d.groupby("enfoque", sort=False)
    resumen = [c for c in d.columns if c.endswith(("_pm4py", "_estandar")) and not c.startswith("viola")]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(g[resumen].mean().round(3).to_string())
    viol = [c for c in d.columns if c.startswith("viola")]
    print(g[viol].mean().T.round(3).to_string())
    print(f"[ok] {salida}")


if __name__ == "__main__":
    main()
