#!/usr/bin/env python3
"""
12_puntuacion_y_explicabilidad.py — Reglas de negocio en el ranking y por qué sale (o no) cada resultado

Un documentalista se fía de un buscador cuando entiende su orden. MongoDB permite meter reglas de negocio en
la propia fusión híbrida y explicar cada resultado, sin código de ranking en la aplicación:

  1. $scoreFusion con una expresión propia (combination.method "expression"): pesos por rama y reglas con
     campos del documento, como dar ventaja a las declaraciones (TOTAL) o al material más reciente. También
     una rama de recencia con el operador near sobre la fecha de emisión.
  2. Por qué sale: scoreDetails de $scoreFusion y $rankFusion (aporte de cada rama) y de $search (aporte de
     cada término en BM25).
  3. Por qué NO sale: explain de $vectorSearch con traceDocumentIds indica, para segmentos concretos, si se
     visitaron, con qué puntuación y por qué se descartaron (filtro, puntuación no competitiva...).

Uso:  python 12_puntuacion_y_explicabilidad.py [--modelo voyage-4-large]
"""
from __future__ import annotations

import argparse
from datetime import datetime

from common import (Config, Vectorizador, a_bindata, asegurar_indice, cargar_archivo, cliente_voyage,
                    conectar_mongo, esperar_indices, sincronizar, titulo)


def aportes_bm25(detalle: dict) -> list[tuple[str, float]]:
    """Recorre el árbol de scoreDetails de $search y devuelve (término, aporte) de cada término que coincide."""
    salida = []
    descripcion = detalle.get("description", "")
    if "[BM25Similarity]" in descripcion:
        termino = descripcion.split(":", 2)[-1].split(" [")[0]
        salida.append((termino, detalle["value"]))
        return salida
    for hijo in detalle.get("details", []):
        salida += aportes_bm25(hijo)
    return salida


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="voyage-4-large")
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vect = Vectorizador(cliente_voyage(cfg))
    _, segmentos = cargar_archivo()
    titulo(f"Reglas de negocio y explicabilidad · {args.modelo} · MongoDB {version}")

    vectores = vect.texto([s["minutado_ia"] for s in segmentos], args.modelo, "document", dim=1024)
    col = db["puntuacion"]
    sincronizar(col, [{**s, "emb": a_bindata(v)} for s, v in zip(segmentos, vectores)])
    idx_vec = asegurar_indice(col, "vs_puntuacion", {"fields": [
        {"type": "vector", "path": "emb", "numDimensions": 1024, "similarity": "cosine"},
        {"type": "filter", "path": "anio"}, {"type": "filter", "path": "genero"}]}, tipo="vectorSearch")
    idx_txt = asegurar_indice(col, "fts_puntuacion", {"mappings": {"dynamic": False, "fields": {
        "minutado_ia": {"type": "string", "analyzer": "lucene.spanish"},
        "minutado_manual": {"type": "string", "analyzer": "lucene.spanish"},
        "fecha_emision": {"type": "date"}, "anio": {"type": "number"}, "genero": {"type": "token"},
    }}}, tipo="search")
    esperar_indices(col, [idx_vec, idx_txt])

    def ramas(pregunta: str) -> tuple[list, list, list]:
        q = vect.texto([pregunta], args.modelo, "query", dim=1024)[0]
        semantica = [{"$vectorSearch": {"index": idx_vec, "path": "emb", "queryVector": q, "numCandidates": 200,
                                        "limit": 30}}]
        lexica = [{"$search": {"index": idx_txt, "text": {"path": ["minutado_ia", "minutado_manual"],
                                                          "query": pregunta}}}, {"$limit": 30}]
        return q, semantica, lexica

    # rama de recencia: el operador near puntúa por cercanía a una fecha (pivote: 3 años en milisegundos)
    reciente = [{"$search": {"index": idx_txt, "near": {"path": "fecha_emision", "origin": datetime(2026, 12, 1),
                                                        "pivot": 3 * 365 * 24 * 3600 * 1000}}}, {"$limit": 108}]

    def fusion(pipelines: dict, expresion=None, pesos=None, normalizacion="minMaxScaler", detalles=False) -> dict:
        combinacion = {"method": "expression", "expression": expresion} if expresion else {"weights": pesos}
        return {"$scoreFusion": {"input": {"pipelines": pipelines, "normalization": normalizacion},
                                 "combination": combinacion, "scoreDetails": detalles}}

    def top(etapa: dict, n: int = 5) -> str:
        docs = col.aggregate([etapa, {"$limit": n}, {"$project": {"anio": 1, "minutado_manual": 1}}])
        return ", ".join(f"{d['_id']} ({d['anio']}{', TOTAL' if 'TOTAL' in d['minutado_manual'] else ''})"
                         for d in docs)

    # 1. Reglas de negocio dentro de $scoreFusion --------------------------------------------------------------
    print("1. Reglas de negocio dentro de la fusión híbrida ($scoreFusion con expresión; top 5 con año de emisión)")
    base = {"$add": [{"$multiply": ["$$semantica", 0.7]}, {"$multiply": ["$$lexica", 0.3]}]}
    pregunta = "calles inundadas y vecinos limpiando el barro"
    q, semantica, lexica = ramas(pregunta)
    total = {"$cond": [{"$regexMatch": {"input": "$minutado_manual", "regex": "TOTAL"}}, 0.25, 0]}
    print(f"   «{pregunta}»")
    print(f"     {'0,7·semántica + 0,3·léxica':<40} {top(fusion({'semantica': semantica, 'lexica': lexica}, base))}")
    print(f"     {'  + ventaja a las declaraciones (TOTAL)':<40} "
          f"{top(fusion({'semantica': semantica, 'lexica': lexica}, {'$add': [base, total]}))}")
    pregunta2 = "vecinos que lo han perdido todo"
    _, semantica2, lexica2 = ramas(pregunta2)
    print(f"   «{pregunta2}»")
    print(f"     {'0,7·semántica + 0,3·léxica':<40} {top(fusion({'semantica': semantica2, 'lexica': lexica2}, base))}")
    print(f"     {'  + rama de recencia (near en la fecha)':<40} "
          f"{top(fusion({'semantica': semantica2, 'lexica': lexica2, 'reciente': reciente}, {'$add': [base, {'$multiply': ['$$reciente', 0.3]}]}))}")
    print("   La regla de TOTAL lee un campo del documento ($minutado_manual) dentro de la expresión de la fusión;\n"
          "   la de recencia es una tercera rama ponderada. Ningún código de ranking en la aplicación.")

    # 2. Por qué sale cada resultado -------------------------------------------------------------------------
    print("\n2. Por qué sale el primero")
    d = next(col.aggregate([fusion({"semantica": semantica, "lexica": lexica}, pesos={"semantica": 2, "lexica": 1},
                                   normalizacion="sigmoid", detalles=True),
                            {"$limit": 1}, {"$project": {"det": {"$meta": "scoreDetails"}}}]))
    print(f"   $scoreFusion  {d['_id']}: puntuación {d['det']['value']:.3f} "
          f"(normalización {d['det']['normalization']}, media ponderada)")
    for rama in d["det"]["details"]:
        print(f"     rama {rama['inputPipelineName']:<10} bruta {rama['inputPipelineRawScore']:.3f} "
              f"-> normalizada y ponderada {rama['value']:.3f} (peso {rama['weight']:g})")
    d = next(col.aggregate([{"$rankFusion": {"input": {"pipelines": {"semantica": semantica, "lexica": lexica}},
                                             "combination": {"weights": {"semantica": 2, "lexica": 1}},
                                             "scoreDetails": True}},
                            {"$limit": 1}, {"$project": {"det": {"$meta": "scoreDetails"}}}]))
    ramas = ", ".join(f"{r['inputPipelineName']} puesto {r['rank']} (peso {r['weight']:g})" for r in d["det"]["details"])
    print(f"   $rankFusion   {d['_id']}: {d['det']['value']:.4f} = suma de peso/(60 + puesto) -> {ramas}")
    d = next(col.aggregate([{"$search": {"index": idx_txt, "text": {"path": "minutado_manual", "query": "TOTAL vecina barro"},
                                         "scoreDetails": True}},
                            {"$limit": 1}, {"$project": {"det": {"$meta": "searchScoreDetails"}}}]))
    aportes = ", ".join(f"«{t}» {v:.2f}" for t, v in aportes_bm25(d["det"]))
    print(f"   $search       {d['_id']} para «TOTAL vecina barro»: {d['det']['value']:.2f} = {aportes}")

    # 3. Por qué NO sale un segmento -------------------------------------------------------------------------
    print("\n3. Por qué NO sale: explain de $vectorSearch con traceDocumentIds")
    vigilados = ["DANA24-07", "PALMA21-06", "EURO24-06", "VEGA19-04"]
    etapa = {"index": idx_vec, "path": "emb", "queryVector": q, "numCandidates": 20, "limit": 3,
             "filter": {"anio": {"$gte": 2020}}, "explainOptions": {"traceDocumentIds": vigilados}}
    devueltos = [r["_id"] for r in col.aggregate([{"$vectorSearch": {k: v for k, v in etapa.items()
                                                                     if k != "explainOptions"}}])]
    plan = db.command("explain", {"aggregate": col.name, "pipeline": [{"$vectorSearch": etapa}], "cursor": {}},
                      verbosity="executionStats")
    trazas = []

    def buscar_trazas(nodo):
        if isinstance(nodo, dict):
            if isinstance(nodo.get("vectorTracing"), list):
                trazas.extend(nodo["vectorTracing"])
            for valor in nodo.values():
                buscar_trazas(valor)
        elif isinstance(nodo, list):
            for valor in nodo:
                buscar_trazas(valor)

    buscar_trazas(plan)
    trazas = list({t["documentId"]: t for t in trazas}.values())  # el plan repite la traza en varias secciones
    anio = {s["_id"]: s["anio"] for s in segmentos}
    print(f"   Consulta: «{pregunta}», solo programas de 2020 en adelante, 3 resultados -> {', '.join(devueltos)}")
    for t in trazas:
        estado = "devuelto" if t["documentId"] in devueltos else f"descartado: {t.get('dropReason', '-')}"
        puntuacion = f"{t['vectorSearchScore']:.3f}" if "vectorSearchScore" in t else "  -  "
        print(f"     {t['documentId']:<10} ({anio[t['documentId']]}) visitado={str(t.get('visited')):<5} "
              f"puntuación={puntuacion}  {estado}")
    print("   Filter: lo excluye el filtro · LimitCap: era candidato, pero quedó fuera del límite de resultados ·\n"
          "   NonCompetitiveScore: se visitó, pero no llegó a candidato porque otros puntuaban más.")


if __name__ == "__main__":
    main()
