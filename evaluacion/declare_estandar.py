"""
Verificador DECLARE con la semantica estandar sobre trazas finitas.

Reemplaza a pm4py 2.7.17 (pm4py.algo.conformance.declare.variants.classic.apply_list)
en CONF y en la plausibilidad de RULE-GAN. pm4py tiene tres defectos verificados con
casos minimos (comentarios-cloud/CLOUD.md, 29.16; experimentos/conformidad_estandar.py):
  - chainresponse, chainprecedence, chainsuccession y las alternas exigen que A y B
    alternen estrictamente: A B C B cuenta como violacion de chainresponse(A, B);
  - __check_alt_response recorre model['response'] en vez de model['altresponse'],
    asi que altresponse no se evalua si el modelo no trae response propio;
  - altprecedence(A, B) marca violacion si hay A sin B (deberia cumplirse en vacio).
Ademas pm4py no tiene end, atmost1 ni las plantillas negativas de MINERful.

`apply_list` devuelve los mismos campos que usa el resto del codigo de pm4py
('deviations' como lista de (plantilla, clave), 'dev_fitness', 'is_fit', ...), asi
que es un reemplazo directo.

Plantillas (A y B son actividades; "cumple en vacio" = sin activacion se cumple):
  existence(A)          A ocurre al menos una vez
  absence(A)            A no ocurre
  exactly_one(A)        A ocurre exactamente una vez
  atmost1(A)            A ocurre como mucho una vez
  atleast<n>(A), atmost<n>(A)
  init(A), end(A)       la traza empieza / termina con A
  responded_existence   si ocurre A, ocurre B (antes o despues)
  coexistence           A ocurre si y solo si ocurre B
  noncoexistence        A y B no ocurren juntas
  response              cada A va seguida (no necesariamente justo) de un B
  precedence            cada B tiene un A antes
  succession            response y precedence
  altresponse           cada A va seguida de un B sin otro A entre ambos
  altprecedence         cada B tiene un A antes sin otro B entre ambos
  altsuccession         altresponse y altprecedence
  chainresponse         cada A va seguida inmediatamente de B
  chainprecedence       cada B va precedida inmediatamente de A
  chainsuccession       chainresponse y chainprecedence
  notsuccession         ningun B ocurre despues de un A
  notchainsuccession    A nunca va seguida inmediatamente de B
"""
import re
from typing import Dict, List, Sequence

_CONTEO = re.compile(r"^(atleast|atmost)(\d+)$")


def _alt_response(t: Sequence[str], a: str, b: str) -> bool:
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


def _alt_precedence(t: Sequence[str], a: str, b: str) -> bool:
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


def cumple(plantilla: str, clave, traza: Sequence[str]) -> bool:
    """True si la traza (secuencia de actividades) cumple la restriccion."""
    t = list(traza)
    if plantilla == "existence":
        return clave in t
    if plantilla == "absence":
        return clave not in t
    if plantilla == "exactly_one":
        return t.count(clave) == 1
    if plantilla == "atmost1":
        return t.count(clave) <= 1
    if plantilla == "init":
        return len(t) > 0 and t[0] == clave
    if plantilla == "end":
        return len(t) > 0 and t[-1] == clave
    conteo = _CONTEO.match(plantilla)
    if conteo:
        n = int(conteo.group(2))
        return t.count(clave) >= n if conteo.group(1) == "atleast" else t.count(clave) <= n

    a, b = clave
    ia = [i for i, x in enumerate(t) if x == a]
    ib = [i for i, x in enumerate(t) if x == b]
    if plantilla == "responded_existence":
        return (not ia) or bool(ib)
    if plantilla == "coexistence":
        return bool(ia) == bool(ib)
    if plantilla == "noncoexistence":
        return not (ia and ib)
    if plantilla == "notsuccession":
        return not (ia and ib and ia[0] < ib[-1])
    if plantilla == "notchainsuccession":
        return not any(i + 1 < len(t) and t[i + 1] == b for i in ia)

    resp = all(any(j > i for j in ib) for i in ia)
    prec = all(any(i < j for i in ia) for j in ib)
    cresp = all(i + 1 < len(t) and t[i + 1] == b for i in ia)
    cprec = all(j > 0 and t[j - 1] == a for j in ib)
    if plantilla == "response":
        return resp
    if plantilla == "precedence":
        return prec
    if plantilla == "succession":
        return resp and prec
    if plantilla == "chainresponse":
        return cresp
    if plantilla == "chainprecedence":
        return cprec
    if plantilla == "chainsuccession":
        return cresp and cprec
    if plantilla == "altresponse":
        return _alt_response(t, a, b)
    if plantilla == "altprecedence":
        return _alt_precedence(t, a, b)
    if plantilla == "altsuccession":
        return _alt_response(t, a, b) and _alt_precedence(t, a, b)
    raise ValueError(f"Plantilla DECLARE no soportada: {plantilla}")


def apply_list(secuencias: List[Sequence[str]], modelo: Dict) -> List[dict]:
    """
    Chequea cada secuencia contra el modelo {plantilla: {clave: conteos}}.
    Una entrada por secuencia, con los campos de pm4py:
      deviations      : [(plantilla, clave), ...] restricciones violadas
      no_constr_total : numero de restricciones del modelo
      no_dev_total    : numero de restricciones violadas
      dev_fitness     : 1 - no_dev_total / no_constr_total (1 si el modelo esta vacio)
      is_fit          : sin violaciones
    """
    restricciones = [(p, c) for p, claves in modelo.items() for c in claves]
    n = len(restricciones)
    salida = []
    for s in secuencias:
        t = list(s)
        dev = [(p, c) for p, c in restricciones if not cumple(p, c, t)]
        salida.append({
            "deviations": dev, "no_constr_total": n, "no_dev_total": len(dev),
            "dev_fitness": 1.0 - len(dev) / n if n else 1.0, "is_fit": not dev,
        })
    return salida
