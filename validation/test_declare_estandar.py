"""Unit tests for evaluacion/declare_estandar.py and the metric variants of 29.17
(RED in hours, 2GD with start/end bigrams, DECLARE model with every MINERful template).

Every expected value is small enough to be checked by hand.

Run from the repository root:
    python -m pytest validation/test_declare_estandar.py -v
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluacion import declare_estandar as de  # noqa: E402
from evaluacion import metrics as m  # noqa: E402

AB = ("A", "B")


@pytest.mark.parametrize("plantilla, clave, traza, esperado", [
    # the three templates pm4py 2.7.17 gets wrong
    ("chainresponse", AB, "ABCB", True),
    ("chainresponse", AB, "ACB", False),
    ("altresponse", AB, "ABBAB", True),
    ("altresponse", AB, "AAB", False),
    ("altprecedence", AB, "AABAB", True),
    ("altprecedence", AB, "ABB", False),
    ("altprecedence", AB, "AC", True),
    ("chainprecedence", AB, "ABAB", True),
    ("chainprecedence", AB, "CB", False),
    # templates pm4py does not have
    ("end", "B", "AB", True),
    ("end", "B", "BA", False),
    ("atmost1", "A", "BAC", True),
    ("atmost1", "A", "AA", False),
    ("atleast2", "A", "ABA", True),
    ("atmost2", "A", "AAA", False),
    ("notsuccession", AB, "BA", True),
    ("notsuccession", AB, "ACB", False),
    ("notchainsuccession", AB, "ACB", True),
    ("notchainsuccession", AB, "CAB", False),
    ("noncoexistence", AB, "AC", True),
    ("noncoexistence", AB, "BCA", False),
    # vacuous satisfaction
    ("response", AB, "C", True),
    ("precedence", AB, "C", True),
    ("succession", AB, "AB", True),
    ("succession", AB, "BA", False),
    ("responded_existence", AB, "BA", True),
    ("coexistence", AB, "A", False),
    ("exactly_one", "A", "AA", False),
    ("init", "A", "AB", True),
])
def test_cumple_semantica_estandar(plantilla, clave, traza, esperado):
    assert de.cumple(plantilla, clave, list(traza)) is esperado


def test_plantilla_desconocida_falla():
    with pytest.raises(ValueError):
        de.cumple("notatemplate", AB, ["A"])


def test_apply_list_campos_como_pm4py():
    modelo = {"init": {"A": {}}, "response": {AB: {}}, "precedence": {}}
    r = de.apply_list([list("AB"), list("BA")], modelo)
    assert r[0] == {"deviations": [], "no_constr_total": 2, "no_dev_total": 0,
                    "dev_fitness": 1.0, "is_fit": True}
    assert r[1]["deviations"] == [("init", "A"), ("response", AB)]
    assert r[1]["dev_fitness"] == 0.0


def test_modelo_todas_las_plantillas_resuelve_nombres_y_agrupa_negativas():
    mf = pd.DataFrame({
        "Constraint": ["AtMost1(Authorize Suppliers Invoice payment)'",
                       "NotResponse(Pay, Authorize Suppliers Invoice payment)'",
                       "NotPrecedence(Pay, Authorize Suppliers Invoice payment)'",
                       "End(Pay)", "Precedence(Create, Pay)", "Weird(Pay)",
                       "Response(Create, Pay)"],
        "Trace support": [1.0, 0.95, 0.95, 0.9, 1.0, 1.0, 0.5],
    })
    with pytest.warns(UserWarning):
        modelo = m._minerful_a_modelo_estandar(
            mf, 0.9, ["Create", "Pay", "Authorize Supplier's Invoice payment"])
    auth = "Authorize Supplier's Invoice payment"
    assert modelo == {
        "atmost1": {auth: {"support": 100, "confidence": 100}},
        "notsuccession": {("Pay", auth): {"support": 95, "confidence": 95}},
        "end": {"Pay": {"support": 90, "confidence": 90}},
        "precedence": {("Create", "Pay"): {"support": 100, "confidence": 100}},
    }


def test_modelo_invierte_familia_succession_y_filtra_con_soporte_estandar():
    mf = pd.DataFrame({
        "Constraint": ["Succession(Pay, Create)", "NotSuccession(Create, Pay)",
                       "ChainResponse(Create, Pay)", "Response(Pay, Create)"],
        "Trace support": [1.0, 1.0, 1.0, 1.0],
    })
    trazas = [["Create", "Pay"]] * 9 + [["Create", "X", "Pay"]]
    with pytest.warns(UserWarning, match="semantica estandar"):
        modelo = m._minerful_a_modelo_estandar(mf, 0.9, ["Create", "Pay", "X"], trazas_ref=trazas)
    assert set(modelo) == {"succession", "notsuccession", "chainresponse", "notchainsuccession"}
    assert set(modelo["notchainsuccession"]) == {("Create", "Create"), ("Pay", "Pay"), ("X", "X")}
    assert ("Create", "Pay") in modelo["succession"]        # MINERful lo escribe al reves
    assert ("Pay", "Create") in modelo["notsuccession"]     # ningun Create despues de Pay
    assert ("Create", "Pay") in modelo["chainresponse"]     # 9 de 10 trazas: se queda


def test_modelo_agrega_repeticion_inmediata_solo_si_el_log_no_la_tiene():
    mf = pd.DataFrame({"Constraint": ["Init(A)"], "Trace support": [1.0]})
    trazas = [["A", "B", "B"]] + [["A", "B", "A", "C"]] * 9
    modelo = m._minerful_a_modelo_estandar(mf, 0.9, ["A", "B", "C"], trazas_ref=trazas)
    # A y C nunca se repiten seguidas; B B aparece en 1 de 10 trazas (soporte 0,9: se queda)
    assert set(modelo["notchainsuccession"]) == {("A", "A"), ("B", "B"), ("C", "C")}
    trazas = [["A", "B", "B"]] * 2 + [["A", "B"]] * 8          # B B en 2 de 10: se descarta
    modelo = m._minerful_a_modelo_estandar(mf, 0.9, ["A", "B"], trazas_ref=trazas)
    assert set(modelo["notchainsuccession"]) == {("A", "A")}
    assert de.cumple("notchainsuccession", ("A", "A"), list("ABA"))
    assert not de.cumple("notchainsuccession", ("A", "A"), list("BAA"))


def _log(trazas, horas):
    """trazas: listas de actividades; horas: inicio de cada evento, en horas desde el caso."""
    filas = []
    for i, (t, hs) in enumerate(zip(trazas, horas)):
        for a, h in zip(t, hs):
            inicio = pd.Timestamp("2024-01-01") + pd.Timedelta(days=10 * i, hours=h)
            filas.append({"caseid": f"c{i}", "task": a, "start_timestamp": inicio,
                          "end_timestamp": inicio + pd.Timedelta(minutes=30)})
    return pd.DataFrame(filas)


def test_red_horas_trunca_a_horas_y_compara_con_wasserstein():
    ref = _log([list("ABC")], [[0, 2.5, 4]])        # offsets 0, 2, 4
    sim = _log([list("ABC")], [[0, 2.9, 6]])        # offsets 0, 2, 6
    assert m.compute_red_horas(ref, sim) == pytest.approx(2 / 3)
    assert m.compute_red_horas(ref, ref) == 0


def test_2gd_con_bordes_cuenta_inicio_y_fin():
    ref = _log([list("ABC")], [[0, 1, 2]])
    sim = _log([list("ABCD")], [[0, 1, 2, 3]])
    # sin bordes: {AB, BC} contra {AB, BC, CD} -> 1/3
    assert m.compute_2gd(ref, sim) == pytest.approx(1 / 3)
    # con bordes: {iA, AB, BC, Cf} (1/4 c/u) contra {iA, AB, BC, CD, Df} (1/5 c/u) -> 0.4
    assert m.compute_2gd(ref, sim, bordes=True) == pytest.approx(0.4)
    # mismo contenido con otro tamano: 0
    assert m.compute_2gd(ref, _log([list("ABC")] * 3, [[0, 1, 2]] * 3), bordes=True) == 0


def test_2gd_conteos_es_la_definicion_de_log_distance_measures():
    ref = _log([list("ABC")], [[0, 1, 2]])
    sim = _log([list("ABCD")], [[0, 1, 2, 3]])
    # {iA, AB, BC, Cf} contra {iA, AB, BC, CD, Df}: 3 diferencias (Cf, CD, Df) sobre 4 + 5
    assert m.compute_2gd(ref, sim, bordes=True, conteos=True) == pytest.approx(3 / 9)
    # mismo contenido con el triple de trazas: 8 diferencias sobre 4 + 12 (mide el tamano)
    triple = _log([list("ABC")] * 3, [[0, 1, 2]] * 3)
    assert m.compute_2gd(ref, triple, bordes=True, conteos=True) == pytest.approx(8 / 16)


def test_ctd_1h_agrupa_en_horas_desde_el_ciclo_mas_corto():
    ref = _log([list("AB"), list("AB")], [[0, 1], [0, 4]])        # ciclos 1,5 y 4,5 h
    sim = _log([list("AB"), list("AB")], [[0, 1.2], [0, 6.1]])    # ciclos 1,7 y 6,6 h
    # desde 1,5 h: 0 y 3 contra 0 y 5 -> (0 + 2) / 2
    assert m.compute_ctd_1h(ref, sim) == pytest.approx(1.0)
    assert m.compute_ctd_1h(ref, ref) == 0
