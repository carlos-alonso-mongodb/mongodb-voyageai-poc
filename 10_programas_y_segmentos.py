#!/usr/bin/env python3
"""
10_programas_y_segmentos.py — El programa como documento: búsqueda vectorial anidada y segmentos como resultado

En un archivo el programa es la unidad de catalogación y el segmento, la de recuperación. Con el modelo de
documentos de MongoDB el programa se guarda tal cual: sus metadatos y un array con sus segmentos, cada uno
con su código de tiempo, su minutado y su vector. Sobre ese mismo documento:

  1. Búsqueda vectorial anidada (índice con "nestedRoot", GA en junio de 2026): un índice sobre los vectores
     del array. Devuelve programas, filtra a la vez por campos del programa (parentFilter) y del segmento
     (filter), y puntúa cada programa por su mejor segmento ("max") o por la media de sus segmentos ("avg").
  2. Del programa al momento exacto: con los vectores que trae el propio documento se localiza el segmento.
  3. Búsqueda léxica que devuelve segmentos (returnScope + $meta "searchRootDocumentId"): cada elemento del
     array se puntúa como un documento, con su programa de origen y filtros por campos del programa (hasRoot).
  4. Evaluación a nivel de programa con las consultas del dataset: un vector por programa (resumen) frente a
     la búsqueda anidada por segmentos (max y avg).

Uso:  python 10_programas_y_segmentos.py [--modelo voyage-4-large]
"""
from __future__ import annotations

import argparse

import numpy as np

from common import (Config, Vectorizador, a_bindata, asegurar_indice, cargar_archivo, cargar_consultas,
                    cliente_voyage, conectar_mongo, esperar_indices, evaluar, imprimir_tabla, pct, segundos,
                    sincronizar, titulo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="voyage-4-large")
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vect = Vectorizador(cliente_voyage(cfg))
    programas, segmentos = cargar_archivo()
    consultas = cargar_consultas()
    titulo(f"El programa como documento: búsqueda anidada · {args.modelo} · MongoDB {version}")

    # 0. Un documento por programa, con sus segmentos (y sus vectores) dentro ---------------------------------
    v_seg = vect.texto([s["minutado_ia"] for s in segmentos], args.modelo, "document", dim=1024)
    v_prog = vect.texto([f"{p['titulo']}. {p['resumen']}" for p in programas], args.modelo, "document", dim=1024)
    vector_de = {s["_id"]: v for s, v in zip(segmentos, v_seg)}
    por_id = {s["_id"]: s for s in segmentos}
    docs = []
    for p, vp in zip(programas, v_prog):
        docs.append({
            "_id": p["_id"], "titulo": p["titulo"], "serie": p["serie"], "genero": p["genero"],
            "fecha_emision": p["fecha_emision"], "anio": p["fecha_emision"].year, "lugares": p["lugares"],
            "resumen": p["resumen"], "emb_resumen": a_bindata(vp),
            "segmentos": [{
                "id": sid, "tc_in": por_id[sid]["tc_in"], "tc_out": por_id[sid]["tc_out"],
                "inicio": segundos(por_id[sid]["tc_in"]),
                "minutado_ia": por_id[sid]["minutado_ia"], "minutado_manual": por_id[sid]["minutado_manual"],
                "emb": a_bindata(vector_de[sid]),
            } for sid in p["segmentos"]],
        })
    col = db["programas_anidados"]
    sincronizar(col, docs)

    idx_vec = asegurar_indice(col, "vs_programas", {
        "nestedRoot": "segmentos",
        "fields": [
            # vector de cada segmento, dentro del array (la cuantización binaria aún no se admite en anidados)
            {"type": "vector", "path": "segmentos.emb", "numDimensions": 1024, "similarity": "cosine",
             "quantization": "scalar"},
            # y un vector por programa en la raíz del documento, en el mismo índice
            {"type": "vector", "path": "emb_resumen", "numDimensions": 1024, "similarity": "cosine"},
            {"type": "filter", "path": "segmentos.inicio"},                       # filtro de segmento
            {"type": "filter", "path": "genero"}, {"type": "filter", "path": "anio"},  # filtros de programa
            {"type": "filter", "path": "lugares"},
        ]}, tipo="vectorSearch")
    idx_txt = asegurar_indice(col, "fts_programas", {"mappings": {"dynamic": False, "fields": {
        "titulo": {"type": "string", "analyzer": "lucene.spanish"},
        "genero": {"type": "token"}, "anio": {"type": "number"}, "lugares": {"type": "token"},
        "segmentos": {
            "type": "embeddedDocuments", "dynamic": False,
            "fields": {"minutado_manual": {"type": "string", "analyzer": "lucene.spanish"},
                       "minutado_ia": {"type": "string", "analyzer": "lucene.spanish"}},
            # lo que returnScope devuelve de cada segmento, sin leer el documento completo
            "storedSource": {"include": ["id", "tc_in", "tc_out", "minutado_manual"]},
        },
    }}}, tipo="search")
    esperar_indices(col, [idx_vec, idx_txt])
    print(f"0. {len(docs)} programas en 'programas_anidados', con {len(segmentos)} segmentos dentro; "
          "un índice vectorial anidado y uno de texto")

    def anidada(vector, modo="max", limite=4, filtro=None, filtro_programa=None):
        etapa = {"index": idx_vec, "path": "segmentos.emb", "queryVector": vector, "numCandidates": 150,
                 "limit": limite, "nestedOptions": {"scoreMode": modo}}
        if filtro:
            etapa["filter"] = filtro
        if filtro_programa:
            etapa["parentFilter"] = filtro_programa
        return list(col.aggregate([{"$vectorSearch": etapa},
                                   {"$addFields": {"score": {"$meta": "vectorSearchScore"}}}]))

    def fila(docs_):
        return ", ".join(f"{d['_id']} ({d['anio']}) {d['score']:.3f}" for d in docs_)

    # 1. Búsqueda anidada: max frente a avg, y filtros de programa y de segmento -----------------------------
    print("\n1. Búsqueda vectorial anidada: devuelve PROGRAMAS")
    for pregunta in ["vecinos que lo han perdido todo", "un programa entero sobre inundaciones y riadas"]:
        q = vect.texto([pregunta], args.modelo, "query", dim=1024)[0]
        print(f"   «{pregunta}»")
        print(f"     max (el mejor segmento):     {fila(anidada(q, 'max'))}")
        print(f"     avg (todos sus segmentos):   {fila(anidada(q, 'avg'))}")
    q = vect.texto(["vecinos que lo han perdido todo"], args.modelo, "query", dim=1024)[0]
    print("   Filtros en la misma consulta («vecinos que lo han perdido todo»):")
    print(f"     programas de 2015 en adelante:                     "
          f"{fila(anidada(q, filtro_programa={'anio': {'$gte': 2015}}))}")
    print(f"     informativos, segmento en los 2 primeros minutos:  "
          f"{fila(anidada(q, filtro={'segmentos.inicio': {'$lt': 120}}, filtro_programa={'genero': 'informativo'}))}")

    # 2. Del programa al momento exacto ------------------------------------------------------------------------
    print("\n2. Del programa al momento exacto: el documento trae los vectores de sus segmentos")
    qn = np.asarray(q) / np.linalg.norm(q)
    for prog in anidada(q, "max", limite=3):
        mejores = []
        for s in prog["segmentos"]:
            v = np.asarray(s["emb"].as_vector().data)
            # misma escala que vectorSearchScore con similitud coseno: (1 + coseno) / 2
            mejores.append(((1 + float(qn @ (v / np.linalg.norm(v)))) / 2, s))
        sim, s = max(mejores, key=lambda x: x[0])
        print(f"   {prog['_id']:<11} -> {s['id']} [{s['tc_in']}-{s['tc_out']}] {sim:.3f}  {s['minutado_manual'][:70]}")

    # 3. Búsqueda léxica que devuelve segmentos (returnScope) ------------------------------------------------
    print("\n3. Búsqueda léxica con returnScope: devuelve SEGMENTOS del array, con su programa")
    rs = {"returnScope": {"path": "segmentos"}, "returnStoredSource": True}
    proy = {"$addFields": {"programa": {"$meta": "searchRootDocumentId"}, "score": {"$meta": "searchScore"}}}
    print("   «perdido todo» (frase con hasta 2 palabras de distancia) en el minutado manual:")
    for d in col.aggregate([{"$search": {"index": idx_txt, **rs, "phrase": {
            "path": "segmentos.minutado_manual", "query": "perdido todo", "slop": 2}}}, {"$limit": 4}, proy]):
        print(f"     {d['programa']:<11} {d['id']} [{d['tc_in']}] {d['score']:.2f}  {d['minutado_manual'][:60]}")
    print("   «TOTAL vecina», solo en programas de 2020 en adelante (hasRoot):")
    for d in col.aggregate([{"$search": {"index": idx_txt, **rs, "compound": {
            "must": [{"text": {"path": "segmentos.minutado_manual", "query": "TOTAL vecina"}}],
            "filter": [{"hasRoot": {"operator": {"range": {"path": "anio", "gte": 2020}}}}]}}},
            {"$limit": 3}, proy]):
        print(f"     {d['programa']:<11} {d['id']} [{d['tc_in']}] {d['score']:.2f}  {d['minutado_manual'][:60]}")
    print("   «PG barro agua»: segmentos que coinciden, agrupados por programa:")
    for d in col.aggregate([
            {"$search": {"index": idx_txt, **rs, "text": {"path": "segmentos.minutado_manual", "query": "PG barro agua"}}},
            {"$limit": 20},
            {"$group": {"_id": {"$meta": "searchRootDocumentId"}, "n": {"$sum": 1}, "segmentos": {"$push": "$id"}}},
            {"$sort": {"n": -1, "_id": 1}}, {"$limit": 4}]):
        print(f"     {d['_id']:<11} {d['n']} segmentos: {', '.join(d['segmentos'][:4])}")

    # 4. Evaluación a nivel de programa ----------------------------------------------------------------------
    programa_de = {s["_id"]: s["programa_id"] for s in segmentos}
    consultas_prog = [{**c, "relevantes": sorted({programa_de[r] for r in c["relevantes"]})} for c in consultas]
    qvs = vect.texto([c["consulta"] for c in consultas], args.modelo, "query", dim=1024)

    def ranking(etapa_fn):
        return {c["id"]: [d["_id"] for d in col.aggregate([{"$vectorSearch": etapa_fn(v)}, {"$project": {"_id": 1}}])]
                for c, v in zip(consultas_prog, qvs)}

    variantes = {
        "Un vector por programa (título + resumen)": lambda v: {
            "index": idx_vec, "path": "emb_resumen", "queryVector": v, "numCandidates": 100, "limit": 10},
        "Anidada por segmentos, max": lambda v: {
            "index": idx_vec, "path": "segmentos.emb", "queryVector": v, "numCandidates": 150, "limit": 10,
            "nestedOptions": {"scoreMode": "max"}},
        "Anidada por segmentos, avg": lambda v: {
            "index": idx_vec, "path": "segmentos.emb", "queryVector": v, "numCandidates": 150, "limit": 10,
            "nestedOptions": {"scoreMode": "avg"}},
    }
    filas = []
    for nombre, etapa in variantes.items():
        r = evaluar(ranking(etapa), consultas_prog, 3)
        filas.append([nombre, pct(r["acierto@1"]), pct(r["acierto@3"]), pct(r["mrr@10"])])
    print(f"\n4. ¿Sale primero el PROGRAMA correcto? ({len(consultas_prog)} consultas, {len(docs)} programas)\n")
    imprimir_tabla(["Variante", "Acierto@1", "Acierto@3", "MRR@10"], filas)
    print("\nLectura: un vector por programa resume el tema pero pierde los momentos concretos; el índice anidado\n"
          "busca en cada segmento y devuelve el programa, sin duplicar datos en otra colección.")


if __name__ == "__main__":
    main()
