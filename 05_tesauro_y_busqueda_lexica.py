#!/usr/bin/env python3
"""
05_tesauro_y_busqueda_lexica.py — Atlas Search para documentalistas: tesauro, erratas, resaltado,
facetas, prefiltro léxico de la búsqueda vectorial y $scoreFusion

La columna más baja del informe es "Híbrida (manual)": el minutado manual es telegráfico y usa jerga
(PG, TOTAL, GC...). Atlas Search aporta la parte léxica que el vector no cubre:

  1. Tesauro de sinónimos (colección `tesauro`): "marea negra" = "chapapote", "PG" = "plano general"...
     Se edita como datos y se aplica en consulta, sin reindexar. Va con un analizador a medida para
     documentalistas: sin tildes, con raíces en español y sin quitar palabras vacías.
  2. Tolerancia a erratas (fuzzy) en la misma consulta.
  3. Resaltado (highlight) de los fragmentos que coinciden.
  4. Facetas ($searchMeta) para navegar el archivo por género, serie, año y lugar.
  5. Prefiltro léxico de la búsqueda vectorial (operador vectorSearch dentro de $search, en preview
     desde noviembre de 2025): "lo semánticamente parecido a X, pero solo segmentos con declaraciones (TOTAL)".
  6. Evaluación sobre el minutado manual: solo léxica (con y sin tesauro/erratas), solo semántica y
     fusiones híbridas $rankFusion (1:1 y 2:1) y $scoreFusion (puntuación normalizada y ponderada).

Requisito: haber ejecutado antes 01_comparativa_modelos.py (reutiliza `segmentos` y sus vectores).
Uso:  python 05_tesauro_y_busqueda_lexica.py [--k 5]
"""
from __future__ import annotations

import argparse
import json

from common import (DATA, Config, Vectorizador, asegurar_indice, cargar_consultas, cliente_voyage, conectar_mongo,
                    esperar_indices, evaluar, imprimir_tabla, indice_existente, metricas, pct, slug, titulo)


def lexica(indice, texto, campo, tesauro=True, erratas=True):
    """Operador léxico: texto con sinónimos del tesauro + texto con tolerancia a erratas."""
    clausulas = [{"text": {"query": texto, "path": campo}}]
    if tesauro:
        clausulas.append({"text": {"query": texto, "path": campo, "synonyms": "tesauro", "matchCriteria": "any"}})
    if erratas:
        clausulas.append({"text": {"query": texto, "path": campo, "fuzzy": {"maxEdits": 1, "prefixLength": 2}}})
    return {"$search": {"index": indice, "compound": {"should": clausulas}}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="voyage-4-large")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--dim", type=int, default=1024)
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vo = cliente_voyage(cfg)
    vect = Vectorizador(vo)
    col = db["segmentos"]
    idx_vec = indice_existente(col, "vs_segmentos")
    campo_vec = f"emb.{slug(args.modelo)}"
    titulo(f"Atlas Search para el archivo · MongoDB {version}")

    # Tesauro: una colección normal de MongoDB que Atlas Search usa como fuente de sinónimos
    tesauro = json.loads((DATA / "tesauro.json").read_text(encoding="utf-8"))["sinonimos"]
    db["tesauro"].delete_many({})
    db["tesauro"].insert_many(tesauro)
    print(f"Tesauro cargado: {len(tesauro)} equivalencias en la colección 'tesauro'")

    definicion = {
        # Analizador a medida para documentalistas: sin tildes ("apagon" = "apagón"), raíces en español
        # ("inundaciones" = "inundación") y SIN eliminar palabras vacías, para que el tesauro admita
        # expresiones como "unidad militar de emergencias".
        "analyzers": [{
            "name": "es_documental",
            "tokenizer": {"type": "standard"},
            "tokenFilters": [{"type": "lowercase"}, {"type": "icuFolding"},
                             {"type": "snowballStemming", "stemmerName": "spanish"}],
        }],
        "mappings": {"dynamic": False, "fields": {
            "minutado_ia": {"type": "string", "analyzer": "es_documental"},
            "minutado_manual": {"type": "string", "analyzer": "es_documental"},
            "titulo": {"type": "string", "analyzer": "es_documental"},
            "genero": {"type": "token"}, "serie": {"type": "token"}, "lugares": {"type": "token"},
            "anio": {"type": "number"},
            # el mismo índice de texto admite un campo vectorial para la búsqueda con prefiltro léxico
            "emb": {"type": "document", "fields": {slug(args.modelo): {"type": "document", "fields": {
                "manual": {"type": "vector", "numDimensions": args.dim, "similarity": "cosine"}}}}},
        }},
        "synonyms": [{"name": "tesauro", "analyzer": "es_documental", "source": {"collection": "tesauro"}}],
    }
    idx = asegurar_indice(col, "fts_avanzado", definicion, tipo="search")
    esperar_indices(col, [idx])
    proy = {"$project": {"tc_in": 1, "titulo": 1, "minutado_manual": 1}}

    # 1. Tesauro --------------------------------------------------------------------------------------
    print("\n1. Tesauro: búsqueda léxica sobre el minutado manual, que nunca usa esas palabras (top-3)")
    for texto, correcto in [("cero eléctrico", "APAGON25-01"), ("seísmo", "LORCA11-01"), ("pájaros", "PRESTIGE02-04"),
                            ("depresión aislada en niveles altos", "DANA24-01")]:
        print(f"   «{texto}»  (correcto: {correcto})")
        for con in (False, True):
            ids = [d["_id"] for d in col.aggregate([lexica(idx, texto, "minutado_manual", tesauro=con, erratas=False),
                                                    {"$limit": 3}, {"$project": {"_id": 1}}])]
            marcados = [f"{i} ✓" if i == correcto else i for i in ids]
            print(f"     {'con' if con else 'sin'} tesauro: {', '.join(marcados) or 'ningún resultado'}")

    # 2. Erratas --------------------------------------------------------------------------------------
    print("\n2. Erratas: «prestije chapapote boluntarios»")
    for d in col.aggregate([lexica(idx, "prestije chapapote boluntarios", "minutado_manual"), {"$limit": 2}, proy]):
        print(f"   [{d['_id']}] {d['minutado_manual']}")

    # 3. Resaltado ------------------------------------------------------------------------------------
    print("\n3. Resaltado de coincidencias: «UME rescata conductores»")
    for d in col.aggregate([
        {"$search": {"index": idx, "text": {"query": "UME rescata conductores", "path": "minutado_ia",
                                             "synonyms": "tesauro", "matchCriteria": "any"},
                     "highlight": {"path": "minutado_ia"}}},
        {"$limit": 2}, {"$project": {"resaltado": {"$meta": "searchHighlights"}}},
    ]):
        partes = ["".join(f"[{t['value']}]" if t["type"] == "hit" else t["value"] for t in h["texts"])
                  for h in d["resaltado"]]
        print(f"   [{d['_id']}] ... {' ... '.join(partes)[:160]}")

    # 4. Facetas --------------------------------------------------------------------------------------
    print("\n4. Facetas ($searchMeta) para «inundación riada agua»:")
    meta = next(col.aggregate([{"$searchMeta": {"index": idx, "facet": {
        "operator": {"compound": lexica(idx, "inundación riada agua", "minutado_ia")["$search"]["compound"]},
        "facets": {
            "genero": {"type": "string", "path": "genero"},
            "lugar": {"type": "string", "path": "lugares", "numBuckets": 6},
            "decada": {"type": "number", "path": "anio", "boundaries": [1980, 1990, 2000, 2010, 2020, 2030]},
        }}}}]))
    print(f"   total: {meta['count']['lowerBound']} segmentos")
    for nombre, faceta in meta["facet"].items():
        cubos = ", ".join(f"{b['_id']}: {b['count']}" for b in faceta["buckets"])
        print(f"   {nombre:7s} -> {cubos}")

    # 5. Prefiltro léxico ------------------------------------------------------------------------------
    pregunta = "personas que han perdido su casa o su sustento"
    qv = vect.texto([pregunta], args.modelo, "query", dim=args.dim)[0]
    print(f"\n5. Vectorial «{pregunta}» con prefiltro léxico: solo segmentos con TOTAL (declaraciones)")
    for d in col.aggregate([{"$search": {"index": idx, "vectorSearch": {
            "path": f"{campo_vec}.manual", "queryVector": qv, "numCandidates": 200, "limit": 5,
            "filter": {"text": {"path": "minutado_manual", "query": "TOTAL"}}}}}, proy]):
        print(f"   [{d['_id']}] {d['minutado_manual'][:100]}")

    # 6. Evaluación sobre el minutado manual -----------------------------------------------------------
    consultas = cargar_consultas()
    qvs = vect.texto([q["consulta"] for q in consultas], args.modelo, "query", dim=args.dim)
    def vector(v, limite=30):
        return [{"$vectorSearch": {"index": idx_vec, "path": f"{campo_vec}.manual", "queryVector": v,
                                   "numCandidates": 450, "limit": limite}}]

    def texto(q, extras):
        return [lexica(idx, q, "minutado_manual", tesauro=extras, erratas=extras), {"$limit": 30}]

    def rank_fusion(q, v, extras, pesos=(1, 1)):
        return [{"$rankFusion": {"input": {"pipelines": {"semantica": vector(v), "lexica": texto(q, extras)}},
                                 "combination": {"weights": {"semantica": pesos[0], "lexica": pesos[1]}}}}]

    variantes = {
        "Solo léxica (Atlas Search)": lambda q, v: texto(q, False),
        "Solo léxica + tesauro + erratas": lambda q, v: texto(q, True),
        f"Solo semántica ({args.modelo})": lambda q, v: vector(v),
        "$rankFusion 1:1": lambda q, v: rank_fusion(q, v, False),
        "$rankFusion 1:1 + tesauro + erratas": lambda q, v: rank_fusion(q, v, True),
        "$rankFusion 2:1 + tesauro + erratas": lambda q, v: rank_fusion(q, v, True, (2, 1)),
        "$scoreFusion 2:1 (sigmoid) + tesauro + erratas": lambda q, v: [{"$scoreFusion": {
            "input": {"pipelines": {"semantica": vector(v), "lexica": texto(q, True)}, "normalization": "sigmoid"},
            "combination": {"weights": {"semantica": 2, "lexica": 1}}}}],
    }
    sub = [q for q in consultas if q["tipo"] in ("tesauro", "jerga", "errata")]
    filas = []
    for nombre, etapas in variantes.items():
        ranking = {q["id"]: [d["_id"] for d in col.aggregate([*etapas(q["consulta"], v), {"$limit": 10},
                                                                {"$project": {"_id": 1}}])]
                   for q, v in zip(consultas, qvs)}
        filas.append([nombre, *metricas(ranking, consultas, args.k), pct(evaluar(ranking, sub, 1)["acierto@1"])])
    print(f"\n6. Búsqueda sobre el MINUTADO MANUAL ({len(consultas)} consultas; {len(sub)} de tesauro, jerga o erratas):\n")
    imprimir_tabla(["Variante", "Acierto@1", f"Acierto@{args.k}", "MRR@10",
                    f"Tesauro/jerga/erratas @1 ({len(sub)})"], filas)


if __name__ == "__main__":
    main()
