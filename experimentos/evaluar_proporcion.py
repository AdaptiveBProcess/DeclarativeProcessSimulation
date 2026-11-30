"""
Evalua los logs generados con la proporcion del entrenamiento (--proporcion-train de los
generadores), siguiendo la metodologia de CVAE (Graziosi et al., arXiv 2411.02131, Sec. V):

  - cada log generado tiene tantas trazas como el test y la proporcion de trazas que
    cumplen la regla del log de entrenamiento (subtrain);
  - RED, CTD y 2GD contra el TEST COMPLETO, con las definiciones de log_distance_measures
    (RED y CTD en horas enteras; 2GD con inicio y fin de traza, sobre conteos);
  - las mismas distancias por clase (cumple / no cumple), que no dependen de que la
    proporcion del test sea otra. La clase es la real de cada traza. Aqui 2GD va en
    proporciones: las clases no tienen el mismo numero de trazas que las del test;
  - CONF: restricciones DECLARE con soporte >= 0.9, en las variantes generadas que no
    estan en el entrenamiento (su nota 8). Diferencia con ellos: se minan del train y no
    del log completo, para no usar el test (CLOUD.md 29.17);
  - numero de variantes, y cuantas estan en el train y en el test (su Tabla III);
  - proporcion condicional recalculada sobre lo generado (su Tabla IV);
  - cota train_log: el train (subtrain + validacion) partido en bloques cronologicos del
    tamano del test (ellos, 4 bloques). Se descartan los casos mas antiguos que sobran.

Uso:
    python experimentos/evaluar_proporcion.py --log RunningExample --regla r1_directly_TaskB_TaskC

Resultado en experimentos/resultados/<log>/<regla>_ptrain/: por_corrida.csv, resumen.csv y
efecto_proporcion.csv (distancia al test completo debida solo a la proporcion)
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))

DIMENSIONES = {
    "Eficiencia": ["seg_entrenamiento", "seg_generacion", "intentos_por_traza"],
    "Fidelidad, log completo": ["RED", "CTD", "2GD", "RED_norm", "2GD_prop", "freq_act"],
    "Fidelidad, trazas que cumplen": ["RED_cumple", "CTD_cumple", "2GD_prop_cumple", "freq_act_cumple"],
    "Fidelidad, trazas que no cumplen": ["RED_no_cumple", "CTD_no_cumple", "2GD_prop_no_cumple",
                                         "freq_act_no_cumple"],
    "Control condicional": ["prop_cumple", "dif_train", "prop_natural", "cumple_pedidas", "evita_no_pedidas"],
    "Novedad": ["variantes", "variantes_en_train", "variantes_en_test", "novedad_trazas",
                "novedad_variantes", "novedad_validada"],
    "Plausibilidad": ["CONF", "CONF_variantes_nuevas", "CONF_cumple", "CONF_no_cumple",
                      "plaus_estricta", "compat_rol_act", "novedad_valida"],
    "Diversidad": ["diversidad_dl", "diversidad_dl_ref", "razon_variantes", "razon_variantes_ref"],
}


def _conf(tr, modelo) -> float:
    import numpy as np
    from evaluacion.declare_estandar import apply_list
    return float(np.mean([r["dev_fitness"] for r in apply_list(tr, modelo)])) if tr and modelo else float("nan")


def evaluar_log(sim, ref: dict, regla: dict) -> dict:
    import numpy as np
    from evaluacion import metrics as m
    from evaluacion import metricas_cambio as mc
    from evaluacion.declare_estandar import apply_list
    sim = sim.copy()
    if "role" not in sim.columns and "user" in sim.columns and sim["user"].notna().any():
        sim["role"] = sim["user"]
    test = ref["test"]
    out = {
        "RED": m.compute_red_horas(test, sim), "CTD": m.compute_ctd_1h(test, sim),
        "2GD": m.compute_2gd(test, sim, bordes=True, conteos=True),
        "RED_norm": m.compute_red(test, sim), "2GD_prop": m.compute_2gd(test, sim, bordes=True),
        "freq_act": mc.compute_freq_actividades(test, sim),
    }
    partes = dict(zip(("cumple", "no_cumple"), mc.separar_por_regla(sim, regla)))
    for clase, parte in partes.items():
        r = ref["test_" + clase]
        vacia = parte.empty
        out[f"RED_{clase}"] = float("nan") if vacia else m.compute_red_horas(r, parte)
        out[f"CTD_{clase}"] = float("nan") if vacia else m.compute_ctd_1h(r, parte)
        out[f"2GD_prop_{clase}"] = float("nan") if vacia else m.compute_2gd(r, parte, bordes=True)
        out[f"freq_act_{clase}"] = float("nan") if vacia else mc.compute_freq_actividades(r, parte)
        out[f"CONF_{clase}"] = _conf(list(mc.trazas(parte).values()), ref["modelo_" + clase])

    con_label = "label" in sim.columns and set(sim["label"].dropna()) == {"deviant", "regular"}
    c = mc.compute_control(sim, regla, ref["p_train"], "label" if con_label else None, "deviant")
    out.update({"prop_cumple": c["prop_cumple"], "dif_train": c["error_proporcion"],
                "cumple_pedidas": c.get("tasa_cumple_pedidas", float("nan")),
                "evita_no_pedidas": c.get("tasa_evita_no_pedidas", float("nan"))})

    tr = list(mc.trazas(sim).values())
    variantes, nuevas = set(tr), [t for t in tr if t not in ref["vistas"]]
    viola = [bool(r["deviations"]) for r in apply_list(tr, ref["modelo"])]
    out.update({
        "n_trazas": len(tr), "variantes": len(variantes),
        "variantes_en_train": len(variantes & ref["vistas"]),
        "variantes_en_test": len(variantes & ref["variantes_test"]),
        "novedad_trazas": len(nuevas) / len(tr),
        "novedad_variantes": len(variantes - ref["vistas"]) / len(variantes),
        "novedad_validada": float(np.mean([t in ref["variantes_test"] for t in nuevas])) if nuevas else float("nan"),
        "CONF": _conf(tr, ref["modelo"]),
        "CONF_variantes_nuevas": _conf(list(variantes - ref["vistas"]), ref["modelo"]),
        "plaus_estricta": 1 - float(np.mean(viola)),
        "novedad_valida": float(np.mean([t not in ref["vistas"] and not v for t, v in zip(tr, viola)])),
        "compat_rol_act": mc.compute_compatibilidad_rol_actividad(ref["train"], sim),
    })
    out.update(mc.compute_diversidad(sim))
    out.update({f"{k}_ref": v for k, v in ref["div_test"].items()})
    return out


def bloques_train(train, tam: int) -> list:
    """Bloques cronologicos (por inicio del caso) del tamano del test, del mas antiguo al
    mas reciente; los casos mas antiguos que sobran se descartan."""
    orden = list(train.groupby("caseid")["start_timestamp"].min().sort_values(kind="mergesort").index)
    k = len(orden) // tam
    orden = orden[len(orden) - k * tam:]
    return [train[train["caseid"].isin(orden[i * tam:(i + 1) * tam])] for i in range(k)]


def efecto_proporcion(ref: dict, q: dict, reps: int = 200, semilla: int = 0):
    """Distancia al test completo de un generador perfecto por clase: cada clase del test,
    repetida o submuestreada hasta la meta del training. Solo cambia la proporcion, asi que
    es lo que se mide aunque el generador no se equivoque en nada. Promedio de `reps` logs."""
    import numpy as np
    import pandas as pd
    from evaluacion import metrics as m
    from evaluacion import metricas_cambio as mc
    rng, test, filas = np.random.default_rng(semilla), ref["test"], []
    clases = [({c: g for c, g in ref[k].groupby("caseid")}, meta) for k, meta in
              (("test_cumple", q["meta_cumplen"]), ("test_no_cumple", q["n_test"] - q["meta_cumplen"]))]
    for _ in range(reps):
        partes = []
        for grupos, meta in clases:
            ids = list(grupos)
            elegidos = ids * (meta // len(ids)) + list(rng.choice(ids, meta % len(ids), replace=False))
            partes += [grupos[c].assign(caseid=f"{c}_{i}_{len(partes)}") for i, c in enumerate(elegidos)]
        s = pd.concat(partes)
        filas.append({"RED": m.compute_red_horas(test, s), "CTD": m.compute_ctd_1h(test, s),
                      "2GD": m.compute_2gd(test, s, bordes=True, conteos=True),
                      "RED_norm": m.compute_red(test, s), "2GD_prop": m.compute_2gd(test, s, bordes=True),
                      "freq_act": mc.compute_freq_actividades(test, s)})
    return pd.DataFrame(filas).mean()


def _natural(enfoque: str, meta: dict) -> float:
    """Proporcion que cumple en lo que el modelo genera sin imponer la regla."""
    if enfoque == "RULE-GAN" and meta.get("examinadas_cumplen") is not None:
        return meta["examinadas_cumplen"] / (meta["examinadas_cumplen"] + meta["examinadas_no_cumplen"])
    return float("nan")


def evaluar(log: str, regla_id: str) -> None:
    import numpy as np
    import pandas as pd
    import evaluar as ev
    from evaluacion import metricas_cambio as mc
    from evaluacion.metrics import discover_conf_model
    from experimentos import proporcion as pr
    from support_modules import traces_evaluation as te

    regla = te.extract_rules(path=str(ev.COMUN / log / "reglas" / f"{regla_id}.ini"))
    q = pr.proporcion_entrenamiento(log, regla_id)
    train, test = ev._comun(log, "train"), ev._comun(log, "test")
    ref = {"train": train, "test": test, "p_train": q["p"], "vistas": set(mc.trazas(train).values()),
           "variantes_test": set(mc.trazas(test).values()), "div_test": mc.compute_diversidad(test),
           "modelo": discover_conf_model(train, 0.9, plantillas="todas")[0]}
    ref["test_cumple"], ref["test_no_cumple"] = mc.separar_por_regla(test, regla)
    for clase, parte in zip(("cumple", "no_cumple"), mc.separar_por_regla(train, regla)):
        ref["modelo_" + clase] = discover_conf_model(parte, 0.9, plantillas="todas")[0]
    n = {k: sum(len(v) for v in ref[k].values()) for k in ("modelo", "modelo_cumple", "modelo_no_cumple")}
    p_test = ref["test_cumple"]["caseid"].nunique() / test["caseid"].nunique()
    print(f"[evaluar] {log} / {regla_id}: proporcion subtrain {q['p']:.3f} ({q['meta_cumplen']} de "
          f"{q['n_test']}), test {p_test:.3f}; variantes test {len(ref['variantes_test'])} "
          f"({len(ref['variantes_test'] & ref['vistas'])} en train); restricciones {n}")

    filas = []
    for i, b in enumerate(bloques_train(train, test["caseid"].nunique()), start=1):
        filas.append({"enfoque": "train_log (cota)", "corrida": i, **evaluar_log(b, ref, regla)})
    for nombre, (carpeta, sufijo) in ev.ENFOQUES.items():
        base = AQUI / carpeta / "ejecuciones" / log / (regla_id + pr.SUFIJO + sufijo)
        for c in sorted(base.glob("corrida_*")):
            meta = json.loads((c / "meta.json").read_text(encoding="utf-8"))
            df = ev._log(c / f"{log}.csv")
            k = df["caseid"].nunique()
            filas.append({"enfoque": nombre, "corrida": int(c.name.split("_")[1]),
                          "seg_entrenamiento": meta.get("segundos_entrenamiento"),
                          "seg_generacion": meta.get("segundos"),
                          "intentos_por_traza": meta["intentos"] / k if meta.get("intentos") and k else np.nan,
                          "prop_natural": _natural(nombre, meta), **evaluar_log(df, ref, regla)})

    efecto = efecto_proporcion(ref, q)
    d = pd.DataFrame(filas)
    salida = AQUI / "resultados" / log / (regla_id + pr.SUFIJO)
    salida.mkdir(parents=True, exist_ok=True)
    d.to_csv(salida / "por_corrida.csv", index=False)
    efecto.rename("distancia").rename_axis("metrica").to_csv(salida / "efecto_proporcion.csv")
    print("Generador perfecto por clase con la proporcion del training:", efecto.round(3).to_dict())
    cols = [x for xs in DIMENSIONES.values() for x in xs if x in d.columns]
    g = d.groupby("enfoque", sort=False)[cols]
    media, desv = g.mean(), g.std(ddof=1)
    res = []
    for dim, xs in DIMENSIONES.items():
        for x in (x for x in xs if x in d.columns):
            fila = {"dimension": dim, "metrica": x}
            for e in media.index:
                mu, sd = media.loc[e, x], desv.loc[e, x]
                fila[e] = "" if pd.isna(mu) else (f"{mu:.3f}" if pd.isna(sd) else f"{mu:.3f} ± {sd:.3f}")
            res.append(fila)
    res = pd.DataFrame(res)
    res.to_csv(salida / "resumen.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(d.groupby("enfoque", sort=False).agg(corridas=("corrida", "count"), trazas_min=("n_trazas", "min"),
                                               trazas_max=("n_trazas", "max")).to_string())
    print(res.to_string(index=False))
    print(f"[ok] {salida}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--regla", required=True)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(RAIZ)
    evaluar(args.log, args.regla)
