#!/usr/bin/env python3
"""
09_nano_local.py — voyage-4-nano en vuestras máquinas y el espacio vectorial compartido de voyage-4

voyage-4-nano es un modelo de pesos abiertos (Hugging Face: MongoDB/voyage-4-nano): se ejecuta en local,
en CPU o GPU propia, sin que el texto salga de vuestra infraestructura y sin coste por llamada.
Lo que lo hace interesante es que la familia voyage-4 (large, 4, lite y nano) comparte espacio
vectorial: un archivo vectorizado con voyage-4-large se puede consultar con vectores de voyage-4-nano.

  1. Vectoriza el minutado con los cuatro modelos (nano en local) y lo guarda en `espacio_compartido`.
  2. Matriz "modelo de los documentos × modelo de las consultas" (acierto@1 y MRR@10) con $vectorSearch.
  3. Latencia de vectorizar una consulta: nano en local frente a la API.

Lectura: el archivo se vectoriza una vez, en lote, con el mejor modelo; cada consulta usa el modelo que
convenga (nano on-prem, lite por API...), y se puede cambiar sin reindexar.

Requisito: pip install "voyageai[local]"  (la primera ejecución descarga el modelo de Hugging Face)
Uso:  python 09_nano_local.py
"""
from __future__ import annotations

import argparse
import statistics
import time

from pymongo import ReplaceOne

from common import (Config, Vectorizador, a_bindata, asegurar_indice, cargar_archivo, cargar_consultas,
                    cliente_voyage, conectar_mongo, esperar_indices, evaluar, imprimir_tabla, pct, slug, titulo)

MODELOS = ["voyage-4-large", "voyage-4", "voyage-4-lite", "voyage-4-nano"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, default=1024, help="2048, 1024, 512 o 256 (todos los modelos voyage-4)")
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vo = cliente_voyage(cfg)
    vect = Vectorizador(vo)
    _, segmentos = cargar_archivo()
    consultas = cargar_consultas()
    titulo(f"voyage-4-nano en local + espacio vectorial compartido · MongoDB {version}")

    modelos = list(MODELOS)
    try:  # carga el modelo local (la primera vez lo descarga) antes de medir nada
        vo.embed(["calentamiento"], model="voyage-4-nano", input_type="query", output_dimension=args.dim)
    except ImportError:
        print('voyage-4-nano necesita:  pip install "voyageai[local]"   -> sigo solo con los modelos por API')
        modelos.remove("voyage-4-nano")

    # 1. Vectorizar con cada modelo ------------------------------------------------------------------
    textos, preguntas = [s["minutado_ia"] for s in segmentos], [q["consulta"] for q in consultas]
    docs_v = {m: vect.texto(textos, m, "document", dim=args.dim) for m in modelos}
    cons_v = {m: vect.texto(preguntas, m, "query", dim=args.dim) for m in modelos}
    col = db["espacio_compartido"]
    col.bulk_write([ReplaceOne({"_id": s["_id"]}, {
        "_id": s["_id"], "programa_id": s["programa_id"], "minutado_ia": s["minutado_ia"],
        "emb": {slug(m): a_bindata(docs_v[m][i]) for m in modelos},
    }, upsert=True) for i, s in enumerate(segmentos)])
    idx = asegurar_indice(col, "vs_espacio", {"fields": [
        {"type": "vector", "path": f"emb.{slug(m)}", "numDimensions": args.dim, "similarity": "cosine"}
        for m in modelos]}, tipo="vectorSearch")
    esperar_indices(col, [idx])
    print(f"1. {len(segmentos)} segmentos vectorizados con {', '.join(modelos)} ({args.dim} dimensiones)")

    # 2. Matriz documentos × consultas ---------------------------------------------------------------
    filas_a1, filas_mrr = [], []
    for m_doc in modelos:
        fila_a1, fila_mrr = [f"documentos {m_doc}"], [f"documentos {m_doc}"]
        for m_con in modelos:
            ranking = {q["id"]: [d["_id"] for d in col.aggregate([
                {"$vectorSearch": {"index": idx, "path": f"emb.{slug(m_doc)}", "queryVector": v,
                                   "numCandidates": 150, "limit": 10}},
                {"$project": {"_id": 1}}])] for q, v in zip(consultas, cons_v[m_con])}
            r = evaluar(ranking, consultas, 1)
            fila_a1.append(pct(r["acierto@1"]))
            fila_mrr.append(pct(r["mrr@10"]))
        filas_a1.append(fila_a1)
        filas_mrr.append(fila_mrr)
    cabeceras = ["", *[f"consultas {m}" for m in modelos]]
    print(f"\n2. Acierto@1 sobre el minutado IA ({len(consultas)} consultas). Filas: modelo con el que se "
          "vectorizó el archivo; columnas: modelo de la consulta.\n")
    imprimir_tabla(cabeceras, filas_a1)
    print("\n   MRR@10:\n")
    imprimir_tabla(cabeceras, filas_mrr)

    # 3. Latencia por consulta -----------------------------------------------------------------------
    print("\n3. Tiempo de vectorizar UNA consulta (mediana de 15; nano en esta máquina, el resto por API):")
    for modelo in modelos[::-1]:
        tiempos = []
        for p in preguntas[:15]:
            t0 = time.perf_counter()
            vo.embed([p], model=modelo, input_type="query", output_dimension=args.dim)
            tiempos.append(1000 * (time.perf_counter() - t0))
        donde = "local" if modelo == "voyage-4-nano" else "API"
        print(f"   {modelo:15s} ({donde:5s}) {statistics.median(tiempos):6.0f} ms")

    if "voyage-4-nano" in modelos:
        a1 = {(f[0].split()[-1], m): f[1 + j] for f in filas_a1 for j, m in enumerate(modelos)}
        print(f"\nLectura: nano/nano da {a1[('voyage-4-nano', 'voyage-4-nano')]}; con el archivo vectorizado por "
              f"voyage-4-large y las consultas en nano, {a1[('voyage-4-large', 'voyage-4-nano')]}, sin que las "
              "consultas salgan de vuestra infraestructura.")


if __name__ == "__main__":
    main()
