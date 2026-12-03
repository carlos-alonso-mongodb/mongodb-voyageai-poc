#!/usr/bin/env python3
"""
11_consultas_documentalistas.py — Lo que un documentalista espera de su buscador, en MongoDB Search

Quien viene de un buscador documental clásico trabaja con consultas booleanas, por campo y de proximidad,
con un tesauro jerárquico y con listas ordenadas y paginadas. Todo eso está en MongoDB Search y convive en
el mismo índice y la misma base de datos que la búsqueda semántica:

  1. queryString: AND / OR / NOT, campo:valor, comodines y proximidad ("barro rodillas"~3), y rangos de
     fechas en el mismo $search.
  2. Tesauro jerárquico: sinónimos explícitos, de un solo sentido. Buscar el término genérico («catástrofe
     natural») encuentra sus específicos (terremoto, riada, nevada...), pero no al revés.
  3. Variantes de escritura de nombres propios con un filtro fonético (doubleMetaphone, julio de 2026):
     «Payporta» encuentra Paiporta sin depender de la distancia de edición.
  4. Autocompletado de títulos mientras se escribe, tolerante a erratas.
  5. Facetas de selección múltiple (doesNotAffect): al marcar un género, el resto de géneros sigue contando.
  6. Orden por fecha de emisión y paginación estable (sort + searchAfter).

Uso:  python 11_consultas_documentalistas.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

from common import (DATA, Config, asegurar_indice, cargar_archivo, conectar_mongo, esperar_indices, sincronizar,
                    titulo)

VARIANTES_NOMBRES = ["Payporta", "Gugenheim", "Johanesburgo", "Masagon"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    _, segmentos = cargar_archivo()
    titulo(f"Consultas de documentalista en MongoDB Search · MongoDB {version}")

    col = db["documentalistas"]
    sincronizar(col, segmentos)

    # Tesauro: las equivalencias de siempre y la jerarquía genérico -> específicos como sinónimos explícitos
    tesauro = json.loads((DATA / "tesauro.json").read_text(encoding="utf-8"))
    mapeos = list(tesauro["sinonimos"])
    mapeos += [{"mappingType": "explicit", "input": [j["generico"]], "synonyms": [j["generico"], *j["especificos"]]}
               for j in tesauro["jerarquia"]]
    sincronizar(db["tesauro_jerarquico"], mapeos)

    idx = asegurar_indice(col, "fts_documentalistas", {
        "analyzers": [
            {"name": "es_documental", "tokenizer": {"type": "standard"},
             "tokenFilters": [{"type": "lowercase"}, {"type": "icuFolding"},
                              {"type": "snowballStemming", "stemmerName": "spanish"}]},
            {"name": "fonetico", "tokenizer": {"type": "standard"},
             "tokenFilters": [{"type": "lowercase"}, {"type": "icuFolding"},
                              {"type": "doubleMetaphone", "originalTokens": "include"}]},
        ],
        "mappings": {"dynamic": False, "fields": {
            "minutado_manual": {"type": "string", "analyzer": "es_documental",
                                "multi": {"fonetico": {"type": "string", "analyzer": "fonetico"}}},
            "minutado_ia": {"type": "string", "analyzer": "es_documental",
                            "multi": {"fonetico": {"type": "string", "analyzer": "fonetico"}}},
            "titulo": [{"type": "string", "analyzer": "es_documental"},
                       {"type": "autocomplete", "tokenization": "edgeGram", "minGrams": 2, "maxGrams": 15}],
            "genero": {"type": "token"}, "serie": {"type": "token"}, "lugares": {"type": "token"},
            "anio": {"type": "number"}, "fecha_emision": {"type": "date"},
        }},
        "synonyms": [{"name": "tesauro", "analyzer": "es_documental", "source": {"collection": "tesauro_jerarquico"}}],
    }, tipo="search")
    esperar_indices(col, [idx])
    print(f"{len(segmentos)} segmentos en 'documentalistas'; tesauro con {len(tesauro['sinonimos'])} equivalencias "
          f"y {len(tesauro['jerarquia'])} términos genéricos")

    def buscar(etapa: dict, n: int = 5, proyeccion=None) -> list[dict]:
        return list(col.aggregate([{"$search": {"index": idx, **etapa}}, {"$limit": n},
                                   {"$project": proyeccion or {"anio": 1, "minutado_manual": 1}}]))

    def imprimir(docs: list[dict]) -> None:
        if not docs:
            print("       (ningún resultado)")
        for d in docs:
            print(f"       {d['_id']:<13} ({d['anio']}) {d['minutado_manual'][:72]}")

    # 1. Consultas booleanas, por campo y de proximidad --------------------------------------------------------
    print("\n1. queryString: la sintaxis de un buscador documental (campo por defecto: minutado manual)")
    for consulta in ["TOTAL AND (vecina OR vecino) AND NOT titulo:Bilbao",
                     "(desbord* OR anegad* OR inund*) AND NOT titulo:Bilbao",
                     '"barro rodillas"~3']:
        print(f"     {consulta}")
        imprimir(buscar({"queryString": {"defaultPath": "minutado_manual", "query": consulta}}, n=3))
    print("     TOTAL AND vecin*, emitidos entre 2019 y 2022 (rango de fechas en el mismo $search)")
    imprimir(buscar({"compound": {
        "must": [{"queryString": {"defaultPath": "minutado_manual", "query": "TOTAL AND vecin*"}}],
        "filter": [{"range": {"path": "fecha_emision", "gte": datetime(2019, 1, 1), "lt": datetime(2023, 1, 1)}}]}}, n=4))

    # 2. Tesauro jerárquico -----------------------------------------------------------------------------------
    print("\n2. Tesauro jerárquico (sinónimos explícitos, de un solo sentido) sobre el minutado de IA")

    def programas(texto: str, con_tesauro: bool) -> list[str]:
        operador = {"text": {"path": "minutado_ia", "query": texto}}
        if con_tesauro:
            operador["text"]["synonyms"] = "tesauro"
        docs = buscar(operador, n=60, proyeccion={"programa_id": 1})
        return sorted({d["programa_id"] for d in docs})

    for texto in ["catástrofe natural", "nevada"]:
        sin, con = programas(texto, False), programas(texto, True)
        print(f"     «{texto}»  sin tesauro: {', '.join(sin) or '(nada)'}")
        print(f"     {' ' * (len(texto) + 2)}  con tesauro: {', '.join(con) or '(nada)'}")
    print("     El genérico se expande a sus específicos; «nevada» no sube al genérico ni trae otras catástrofes.")

    # 3. Variantes de escritura de nombres propios (fonética) ------------------------------------------------
    print("\n3. Nombres propios mal escritos: texto normal frente a subcampo fonético (doubleMetaphone)")
    for nombre in VARIANTES_NOMBRES:
        normal = [d["_id"] for d in buscar({"text": {"path": "minutado_ia", "query": nombre}}, n=2,
                                           proyeccion={"_id": 1})]
        fonetico = [d["_id"] for d in buscar({"text": {"path": {"value": "minutado_ia", "multi": "fonetico"},
                                                       "query": nombre}}, n=2, proyeccion={"_id": 1})]
        print(f"     «{nombre}»".ljust(22) + f"texto: {', '.join(normal) or '(nada)':<10} fonético: "
              f"{', '.join(fonetico) or '(nada)'}")

    # 4. Autocompletado ---------------------------------------------------------------------------------------
    print("\n4. Autocompletado de títulos mientras se escribe")
    for parcial in ["filom", "erupcion volcam", "marea neg", "selecc mundial"]:
        docs = buscar({"autocomplete": {"path": "titulo", "query": parcial, "fuzzy": {"maxEdits": 1}}}, n=1,
                      proyeccion={"titulo": 1})
        print(f"     «{parcial}»".ljust(24) + f"-> {docs[0]['titulo'] if docs else '(nada)'}")

    # 5. Facetas de selección múltiple -------------------------------------------------------------------------
    print("\n5. Facetas de selección múltiple: «agua barro inundación» con el género 'informativo' marcado")
    for nota, filtro in [("sin doesNotAffect", {"equals": {"path": "genero", "value": "informativo"}}),
                         ("con doesNotAffect", {"equals": {"path": "genero", "value": "informativo",
                                                           "doesNotAffect": "genero"}})]:
        meta = next(col.aggregate([{"$searchMeta": {"index": idx, "facet": {
            "operator": {"compound": {"must": [{"text": {"path": "minutado_ia", "query": "agua barro inundación"}}],
                                      "filter": [filtro]}},
            "facets": {"genero": {"type": "string", "path": "genero"},
                       "decada": {"type": "number", "path": "anio",
                                  "boundaries": [1980, 1990, 2000, 2010, 2020, 2030]}}}}}]))
        generos = ", ".join(f"{b['_id']}: {b['count']}" for b in meta["facet"]["genero"]["buckets"])
        decadas = ", ".join(f"{b['_id']}s: {b['count']}" for b in meta["facet"]["decada"]["buckets"] if b["count"])
        print(f"     {nota:<18} géneros -> {generos:<45} décadas -> {decadas}")
    print("     Con doesNotAffect la faceta de género sigue mostrando las otras opciones para añadirlas a la selección.")

    # 6. Orden por fecha y paginación ------------------------------------------------------------------------
    print("\n6. «TOTAL» ordenado por fecha de emisión (más reciente primero), de 3 en 3 con searchAfter")
    etapa = {"index": idx, "text": {"path": "minutado_manual", "query": "TOTAL"}, "sort": {"fecha_emision": -1}}
    token = None
    for pagina in (1, 2):
        busqueda = dict(etapa, **({"searchAfter": token} if token else {}))
        docs = list(col.aggregate([{"$search": busqueda}, {"$limit": 3},
                                   {"$project": {"fecha_emision": 1, "token": {"$meta": "searchSequenceToken"}}}]))
        print(f"     página {pagina}: " + ", ".join(f"{d['_id']} ({d['fecha_emision']:%Y-%m-%d})" for d in docs))
        token = docs[-1]["token"]


if __name__ == "__main__":
    main()
