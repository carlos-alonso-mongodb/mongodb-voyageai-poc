#!/usr/bin/env python3
"""
08_cuantizacion.py — De cien segmentos a cientos de millones: Matryoshka, cuantización y BinData

En producción la factura del índice vectorial la marca la RAM. Voyage AI y MongoDB atacan el problema
desde los dos lados, y este script mide cada palanca sobre el dataset:

  1. Matryoshka (Voyage): el mismo modelo da 2048, 1024, 512 o 256 dimensiones.
  2. Cuantización en origen (Voyage, entrenado para ello): int8 y binario (1 bit por dimensión),
     guardados como BSON BinData int8 / int1 e indexados tal cual por Atlas Vector Search.
  3. Cuantización automática del índice (Atlas): se guardan los float32 y el índice usa
     "quantization": "scalar" o "binary". Con binario, Atlas reordena los candidatos con los
     vectores originales, que se quedan en disco (rescoring).
  4. BSON BinData frente a un array de números: bytes reales por vector.
  5. Calculadora de RAM del índice para vuestro volumen:  python 08_cuantizacion.py --volumen 380000000

Uso:  python 08_cuantizacion.py [--volumen 100000000] [--modelo voyage-4-large]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import bson
from bson.binary import Binary, BinaryVectorDtype
from pymongo import ReplaceOne

from common import (Config, Vectorizador, a_bindata, asegurar_indice, cargar_archivo, cargar_consultas,
                    cliente_voyage, conectar_mongo, esperar_indices, imprimir_tabla, metricas, titulo)

# Bytes de RAM por dimensión en el índice (documentación de Atlas Vector Search: a 1024 dimensiones,
# 4 KB por vector float32, 1,07 KB con int8 / cuantización escalar y 0,167 KB con int1 / binaria,
# grafo HNSW incluido).
BYTES_POR_DIM = {"float32": 4.0, "int8": 1.07, "int1": 0.167}


@dataclass
class Variante:
    clave: str          # el vector se guarda en v.<clave>
    nombre: str
    dim: int
    dtype: str          # output_dtype pedido a Voyage: float | int8 | ubinary
    cuantizacion: str   # "quantization" del índice de Atlas: none | scalar | binary

    @property
    def ram(self) -> str:
        """Representación que ocupa la RAM del índice."""
        if self.dtype == "ubinary" or self.cuantizacion == "binary":
            return "int1"
        if self.dtype == "int8" or self.cuantizacion == "scalar":
            return "int8"
        return "float32"


VARIANTES = [
    Variante("f2048", "float32 · 2048 dim", 2048, "float", "none"),
    Variante("f1024", "float32 · 1024 dim", 1024, "float", "none"),
    Variante("f512", "float32 · 512 dim", 512, "float", "none"),
    Variante("f256", "float32 · 256 dim", 256, "float", "none"),
    Variante("i8_1024", "int8 de Voyage · 1024 dim", 1024, "int8", "none"),
    Variante("b2048", "binario de Voyage · 2048 dim", 2048, "ubinary", "none"),
    Variante("b1024", "binario de Voyage · 1024 dim", 1024, "ubinary", "none"),
    Variante("sq1024", "float32 + índice scalar · 1024", 1024, "float", "scalar"),
    Variante("bq1024", "float32 + índice binary · 1024", 1024, "float", "binary"),
]


def a_bson(vector, dtype: str) -> Binary:
    """Vector de Voyage -> BSON BinData del subtipo vector (float32, int8 o int1 empaquetado)."""
    if dtype == "int8":
        return Binary.from_vector(vector, BinaryVectorDtype.INT8)
    if dtype == "ubinary":  # Voyage devuelve dim/8 bytes (0-255): 8 dimensiones por byte
        return Binary.from_vector(vector, BinaryVectorDtype.PACKED_BIT)
    return a_bindata(vector)


def tamano(bytes_: float) -> str:
    for unidad, factor in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if bytes_ >= factor:
            return f"{bytes_ / factor:,.1f} {unidad}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{bytes_:.0f} B"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="voyage-4-large")
    ap.add_argument("--volumen", type=int, default=100_000_000, help="número de vectores para la calculadora")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vect = Vectorizador(cliente_voyage(cfg))
    _, segmentos = cargar_archivo()
    consultas = cargar_consultas()
    titulo(f"Matryoshka, cuantización y BinData · {args.modelo} · MongoDB {version}")

    # 1-3. Vectores en todas las variantes ------------------------------------------------------------
    textos, preguntas = [s["minutado_ia"] for s in segmentos], [q["consulta"] for q in consultas]
    docs_v, cons_v = {}, {}
    for dim, dtype in sorted({(v.dim, v.dtype) for v in VARIANTES}):
        tipo = None if dtype == "float" else dtype
        docs_v[(dim, dtype)] = vect.texto(textos, args.modelo, "document", dim=dim, dtype=tipo)
        cons_v[(dim, dtype)] = vect.texto(preguntas, args.modelo, "query", dim=dim, dtype=tipo)
    print(f"1. {len(docs_v)} combinaciones dimensión × tipo pedidas a Voyage ({vect.tokens:,} tokens nuevos)"
          .replace(",", "."))

    col = db["cuantizacion"]
    col.bulk_write([ReplaceOne({"_id": s["_id"]}, {
        "_id": s["_id"], "programa_id": s["programa_id"],
        "v": {v.clave: a_bson(docs_v[(v.dim, v.dtype)][i], v.dtype) for v in VARIANTES},
    }, upsert=True) for i, s in enumerate(segmentos)])
    campos = []
    for v in VARIANTES:
        campo = {"type": "vector", "path": f"v.{v.clave}", "numDimensions": v.dim,
                 # los vectores int1 se comparan por distancia de Hamming: Atlas exige 'euclidean'
                 "similarity": "euclidean" if v.dtype == "ubinary" else "cosine"}
        if v.cuantizacion != "none":
            campo["quantization"] = v.cuantizacion  # Atlas cuantiza al indexar; el float32 sigue en disco
        campos.append(campo)
    idx = asegurar_indice(col, "vs_cuantizacion", {"fields": campos}, tipo="vectorSearch")
    esperar_indices(col, [idx])
    print(f"2. {len(segmentos)} documentos con {len(VARIANTES)} representaciones del mismo minutado; "
          f"un índice vectorial con {len(campos)} campos")

    def buscar(v: Variante, vector, exacto=False) -> list[str]:
        etapa = {"index": idx, "path": f"v.{v.clave}", "queryVector": a_bson(vector, v.dtype), "limit": 10}
        if exacto:
            etapa["exact"] = True        # ENN: recorre todos los vectores (referencia)
        else:
            etapa["numCandidates"] = 150  # ANN (HNSW)
        return [d["_id"] for d in col.aggregate([{"$vectorSearch": etapa}, {"$project": {"_id": 1}}])]

    referencia = {q["id"]: buscar(VARIANTES[0], cons_v[(2048, "float")][i], exacto=True)
                  for i, q in enumerate(consultas)}
    filas = []
    for v in VARIANTES:
        ranking = {q["id"]: buscar(v, cons_v[(v.dim, v.dtype)][i]) for i, q in enumerate(consultas)}
        coincidencia = sum(len(set(ranking[q]) & set(referencia[q])) for q in ranking) / (10 * len(ranking))
        bytes_vector = v.dim * BYTES_POR_DIM[v.ram]
        filas.append([v.nombre, v.ram, f"{bytes_vector:,.0f} B".replace(",", "."),
                      tamano(bytes_vector * args.volumen), *metricas(ranking, consultas, args.k),
                      f"{100 * coincidencia:.0f} %"])
    print(f"\n3. Calidad y memoria ({len(consultas)} consultas; RAM estimada del índice para "
          f"{args.volumen:,} vectores):\n".replace(",", "."))
    imprimir_tabla(["Variante", "En RAM", "RAM/vector", f"RAM {args.volumen / 1e6:,.0f} M".replace(",", "."),
                    "Acierto@1", f"Acierto@{args.k}", "MRR@10", "Top-10 = float32·2048 exacto"], filas)
    print("   'Top-10 = ...': % de los 10 primeros que coinciden con la búsqueda exacta (ENN) a máxima precisión.")

    # 4. BinData frente a array ------------------------------------------------------------------------
    muestra = {
        "array de números (JSON)": [float(x) for x in docs_v[(1024, "float")][0]],
        "BinData float32": a_bson(docs_v[(1024, "float")][0], "float"),
        "BinData int8": a_bson(docs_v[(1024, "int8")][0], "int8"),
        "BinData int1 (binario)": a_bson(docs_v[(1024, "ubinary")][0], "ubinary"),
    }
    print("\n4. Lo que ocupa en el documento un vector de 1024 dimensiones (BSON):")
    base = len(bson.encode({"v": muestra["array de números (JSON)"]}))
    for nombre, valor in muestra.items():
        n = len(bson.encode({"v": valor}))
        comparacion = "referencia" if n == base else f"{base / n:.1f}".replace(".", ",") + " veces menos"
        print(f"   {nombre:26s} {n:>7,} bytes".replace(",", ".") + f"  ({comparacion})")

    # 5. Calculadora --------------------------------------------------------------------------------
    print(f"\n5. RAM del índice vectorial para {args.volumen:,} vectores (sin márgenes):".replace(",", "."))
    filas = [[f"{dim} dim", *[tamano(args.volumen * dim * BYTES_POR_DIM[t]) for t in ("float32", "int8", "int1")]]
             for dim in (2048, 1024, 512, 256)]
    imprimir_tabla(["Dimensiones", "float32", "int8 / scalar", "int1 / binary"], filas)
    print("   Dimensionad los Search Nodes con un 10-25 % de margen sobre estas cifras. Con 'binary' los\n"
          "   float32 completos siguen en disco para el rescoring; con int1 de Voyage ni siquiera se guardan.")


if __name__ == "__main__":
    main()
