#!/usr/bin/env python3
"""
03_autoembedding.py — Automated Embedding de Atlas Vector Search: búsqueda semántica sin código de vectorización

Hasta ahora la aplicación llamaba a Voyage AI, guardaba el vector y lo mantenía al día.
Con Automated Embedding, MongoDB lo hace por ti:
  · se insertan documentos con texto, sin vectores;
  · el índice (tipo "autoEmbed") llama a Voyage AI al indexar, y otra vez en cada inserción o actualización;
  · la consulta se lanza con texto: {"query": {"text": "..."}}; MongoDB vectoriza la pregunta;
  · se factura en la propia factura de Atlas y no necesita clave de API.

El script:
  1. Carga los segmentos SIN vectores en la colección `auto_segmentos`.
  2. Crea el índice autoEmbed (voyage-4-large por defecto) y uno de texto, y espera a que estén listos.
  3. Busca por texto, con prefiltro por metadatos y en modo híbrido ($rankFusion).
  4. Inserta un segmento nuevo y comprueba que aparece en las búsquedas en segundos, sin código extra.
  5. Evalúa las consultas para comprobar que la calidad es la del modelo elegido.

Requisitos: en clústeres dedicados M10/M20 hay que tener activado el autoescalado de almacenamiento
con tamaño máximo M30 o superior (ver README).

Uso:  python 03_autoembedding.py [--modelo voyage-4-large] [--modelo-consulta voyage-4-lite]
"""
from __future__ import annotations

import argparse
import time

from pymongo.errors import OperationFailure

from common import (Config, asegurar_indice, cargar_archivo, cargar_consultas, conectar_mongo, esperar_indices,
                    imprimir_tabla, metricas, titulo)

NUEVO = {
    "_id": "APAGON25-09", "programa_id": "APAGON25", "orden": 9, "titulo": "El gran apagón",
    "genero": "informativo", "anio": 2025, "tc_in": "00:05:20", "tc_out": "00:06:00",
    "minutado_ia": "A la mañana siguiente, técnicos de la red eléctrica con casco y chaleco revisan los "
                   "transformadores de una subestación para averiguar el origen del fallo.",
    "minutado_manual": "Técnicos red eléctrica revisan transformadores en subestación. Origen del fallo.",
}


def vector_search(indice, texto, limite, filtro=None, modelo_consulta=None):
    etapa = {"index": indice, "path": "minutado_ia", "query": {"text": texto},
             "numCandidates": max(150, limite * 15), "limit": limite}
    if modelo_consulta:
        etapa["model"] = modelo_consulta  # cualquier modelo voyage-4: comparten espacio de embeddings
    if filtro:
        etapa["filter"] = filtro
    return {"$vectorSearch": etapa}


def mostrar(docs):
    for d in docs:
        print(f"    [{d['_id']}] {d['tc_in']} · {d['titulo']} · {d['minutado_ia'][:95]}...")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="voyage-4-large", help="voyage-4-lite | voyage-4 | voyage-4-large")
    ap.add_argument("--modelo-consulta", default=None,
                    help="modelo para vectorizar las preguntas (p. ej. voyage-4-lite, más barato)")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    col = db["auto_segmentos"]
    titulo(f"Automated Embedding · MongoDB {version} · modelo {args.modelo}")

    # 1. Documentos SIN vectores
    _, segmentos = cargar_archivo()
    col.delete_many({})
    col.insert_many(segmentos)
    print(f"1. Insertados {len(segmentos)} segmentos sin ningún vector (solo texto y metadatos)")

    # 2. Índice autoEmbed + índice de texto
    definicion = {"fields": [
        {"type": "autoEmbed", "modality": "text", "path": "minutado_ia", "model": args.modelo,
         "numDimensions": 1024, "quantization": "scalar"},
        {"type": "filter", "path": "genero"}, {"type": "filter", "path": "anio"},
        {"type": "filter", "path": "programa_id"},
    ]}
    try:
        idx_auto = asegurar_indice(col, "auto_minutado", definicion, tipo="vectorSearch")
    except OperationFailure as e:
        raise SystemExit(f"No se pudo crear el índice autoEmbed: {e}\n  -> Revisa los requisitos del README "
                         "(autoescalado de almacenamiento con tamaño máximo >= M30 en M10/M20).")
    idx_txt = asegurar_indice(col, "fts_auto", {"mappings": {"dynamic": False, "fields": {
        "minutado_ia": {"type": "string", "analyzer": "lucene.spanish"}}}}, tipo="search")
    t0 = time.time()
    esperar_indices(col, [idx_auto, idx_txt])
    print(f"2. Índice '{idx_auto}' listo en {time.time() - t0:.0f} s: Atlas ha vectorizado los segmentos con {args.modelo}")

    proyeccion = {"$project": {"titulo": 1, "tc_in": 1, "minutado_ia": 1}}

    # 3. Consultas por texto
    pregunta = "gente atrapada sin poder moverse por la nieve"
    print(f"\n3a. $vectorSearch con texto: «{pregunta}»")
    mostrar(col.aggregate([vector_search(idx_auto, pregunta, 3, modelo_consulta=args.modelo_consulta), proyeccion]))

    print("\n3b. Mismo texto con prefiltro por metadatos (solo programas de 2019 o anteriores):")
    mostrar(col.aggregate([vector_search(idx_auto, pregunta, 3, filtro={"anio": {"$lte": 2019}},
                                         modelo_consulta=args.modelo_consulta), proyeccion]))

    pregunta_h = "UME rescata conductores"
    print(f"\n3c. Híbrida ($rankFusion = autoEmbed + Atlas Search): «{pregunta_h}»")
    hibrida = [{"$rankFusion": {"input": {"pipelines": {
        "semantica": [vector_search(idx_auto, pregunta_h, 20, modelo_consulta=args.modelo_consulta)],
        "lexica": [{"$search": {"index": idx_txt, "text": {"query": pregunta_h, "path": "minutado_ia"}}}, {"$limit": 20}],
    }}}}, {"$limit": 3}, proyeccion]
    mostrar(col.aggregate(hibrida))

    # 4. Sincronización automática
    pregunta_n = "técnicos revisando una subestación eléctrica tras el apagón"
    col.delete_one({"_id": NUEVO["_id"]})
    col.insert_one(dict(NUEVO))
    t0 = time.time()
    print(f"\n4. Insertado el segmento {NUEVO['_id']} (sin vector). Buscando «{pregunta_n}»...")
    encontrado = False
    while time.time() - t0 < 120:
        ids = [d["_id"] for d in col.aggregate([vector_search(idx_auto, pregunta_n, 3), {"$project": {"_id": 1}}])]
        if NUEVO["_id"] in ids:
            encontrado = True
            break
        time.sleep(1)
    print(f"   {'Encontrado' if encontrado else 'Aún no visible'} tras {time.time() - t0:.1f} s: MongoDB lo ha "
          "vectorizado e indexado solo, sin código de embeddings en la aplicación.")
    col.delete_one({"_id": NUEVO["_id"]})

    # 5. Calidad con las consultas de evaluación
    consultas = cargar_consultas()
    rankings = {"sem": {}, "hib": {}}
    for q in consultas:
        rankings["sem"][q["id"]] = [d["_id"] for d in col.aggregate(
            [vector_search(idx_auto, q["consulta"], 10, modelo_consulta=args.modelo_consulta), {"$project": {"_id": 1}}])]
        rankings["hib"][q["id"]] = [d["_id"] for d in col.aggregate([{"$rankFusion": {"input": {"pipelines": {
            "semantica": [vector_search(idx_auto, q["consulta"], 30, modelo_consulta=args.modelo_consulta)],
            "lexica": [{"$search": {"index": idx_txt, "text": {"query": q["consulta"], "path": "minutado_ia"}}},
                       {"$limit": 30}]}}}}, {"$limit": 10}, {"$project": {"_id": 1}}])]
    print(f"\n5. Evaluación con {len(consultas)} consultas (minutado IA):")
    imprimir_tabla(["Variante", "Acierto@1", f"Acierto@{args.k}", "MRR@10"], [
        [f"autoEmbed {args.modelo} · solo significado",
         *metricas(rankings["sem"], consultas, args.k)],
        [f"autoEmbed {args.modelo} · híbrida $rankFusion",
         *metricas(rankings["hib"], consultas, args.k)],
    ])
    print("\nLos vectores generados se guardan en la base de datos interna __mdb_internal_search; "
          "la colección de la aplicación queda limpia.")


if __name__ == "__main__":
    main()
