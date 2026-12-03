#!/usr/bin/env python3
"""
06_grafo_graphlookup.py — GraphRAG en la propia base de datos: grafo de conocimiento + búsqueda vectorial

Un archivo audiovisual es también un grafo: Paiporta es parte de l'Horta Sud, que es parte de Valencia...;
la DANA de 2024 es una inundación, que es un fenómeno meteorológico extremo, que es una catástrofe
natural; y está relacionada con la gota fría de 2019. MongoDB guarda ese grafo como documentos y lo
recorre con $graphLookup, sin una base de datos de grafos aparte:

  1. Expansión geográfica: "Comunitat Valenciana" -> todos sus municipios y enclaves (recursivo)
     -> prefiltro de $vectorSearch. Búsqueda semántica acotada a un territorio aunque el minutado
     no nombre la comunidad.
  2. Expansión taxonómica: "catástrofe natural" -> nevadas, inundaciones, erupciones... -> sus acontecimientos.
  3. "Ver también" en UNA sola agregación: $vectorSearch -> $lookup -> $graphLookup (categorías y
     acontecimientos relacionados) para cada resultado.
  4. Combinación: catástrofes naturales ocurridas en Canarias.

Requisito: haber ejecutado antes 01_comparativa_modelos.py (reutiliza `segmentos` y su índice vectorial).
Uso:  python 06_grafo_graphlookup.py
"""
from __future__ import annotations

import argparse
import json

from common import (DATA, Config, Vectorizador, cliente_voyage, conectar_mongo, indice_existente, slug,
                    titulo)


def descendientes(grafo, raiz: str, relacion: str) -> list[dict]:
    """Todos los nodos que cuelgan de `raiz` por la relación indicada (parte_de / es_un), a cualquier profundidad."""
    res = list(grafo.aggregate([
        {"$match": {"_id": raiz}},
        {"$graphLookup": {"from": "grafo", "startWith": "$_id", "connectFromField": "_id",
                          "connectToField": relacion, "as": "hijos", "depthField": "saltos"}},
        {"$unwind": "$hijos"},
        {"$replaceRoot": {"newRoot": "$hijos"}},
        {"$sort": {"saltos": 1, "_id": 1}},
    ]))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="voyage-4-large")
    ap.add_argument("--dim", type=int, default=1024)
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vect = Vectorizador(cliente_voyage(cfg))
    col = db["segmentos"]
    idx_vec = indice_existente(col, "vs_segmentos")
    path = f"emb.{slug(args.modelo)}.ia"
    titulo(f"Grafo de conocimiento con $graphLookup · MongoDB {version}")

    # Carga del grafo: cada nodo es un documento con sus relaciones como arrays
    grafo = db["grafo"]
    nodos = json.loads((DATA / "grafo.json").read_text(encoding="utf-8"))["nodos"]
    grafo.delete_many({})
    grafo.insert_many(nodos)
    for campo in ("parte_de", "es_un", "relacionado_con"):
        grafo.create_index(campo)  # índices normales: aceleran cada salto del recorrido
    print(f"Grafo cargado: {len(nodos)} nodos (lugares, categorías y acontecimientos)")

    def buscar(texto, filtro=None, limite=4):
        etapa = {"index": idx_vec, "path": path, "queryVector": vect.texto([texto], args.modelo, "query", dim=args.dim)[0],
                 "numCandidates": 200, "limit": limite}
        if filtro:
            etapa["filter"] = filtro
        return list(col.aggregate([{"$vectorSearch": etapa},
                                   {"$project": {"titulo": 1, "lugares": 1, "evento": 1, "minutado_ia": 1}}]))

    def mostrar(docs):
        for d in docs:
            print(f"     [{d['_id']}] {d['titulo'][:48]:48s} | {', '.join(d['lugares'][:3])}")

    # 1. Expansión geográfica ---------------------------------------------------------------------------
    region = "Comunitat Valenciana"
    lugares = descendientes(grafo, region, "parte_de")
    nombres = [n["_id"] for n in lugares]
    print(f"\n1. $graphLookup: lugares dentro de «{region}» ({len(nombres)}, por niveles):")
    for salto in sorted({n["saltos"] for n in lugares}):
        print(f"     nivel {salto + 1}: {', '.join(n['_id'] for n in lugares if n['saltos'] == salto)}")
    pregunta = "vecinos afectados por el agua y el barro"
    print(f"\n   «{pregunta}» sin filtro:")
    mostrar(buscar(pregunta))
    print(f"   «{pregunta}» con prefiltro lugares ∈ {region} (expandido por el grafo):")
    mostrar(buscar(pregunta, {"lugares": {"$in": nombres + [region]}}))

    # 2. Expansión taxonómica --------------------------------------------------------------------------
    categorias = [n["_id"] for n in descendientes(grafo, "catástrofe natural", "es_un") if n["tipo"] == "categoria"]
    eventos = [e["_id"] for e in grafo.find({"tipo": "evento", "es_un": {"$in": categorias + ["catástrofe natural"]}})]
    print(f"\n2. «catástrofe natural» -> categorías {categorias}\n   -> {len(eventos)} acontecimientos: {', '.join(eventos)}")
    pregunta = "imágenes aéreas"
    print(f"   «{pregunta}» solo en catástrofes naturales:")
    mostrar(buscar(pregunta, {"evento": {"$in": eventos}}))

    # 3. Ver también: todo en una agregación ------------------------------------------------------------
    pregunta = "voluntarios limpiando"
    qv = vect.texto([pregunta], args.modelo, "query", dim=args.dim)[0]
    print(f"\n3. «{pregunta}» + contexto del grafo en UNA agregación ($vectorSearch -> $lookup -> $graphLookup):")
    pipeline = [
        {"$vectorSearch": {"index": idx_vec, "path": path, "queryVector": qv, "numCandidates": 200, "limit": 3}},
        {"$lookup": {"from": "grafo", "localField": "evento", "foreignField": "_id", "as": "nodo"}},
        {"$unwind": "$nodo"},
        # cadena de categorías hacia arriba: inundación -> fenómeno meteorológico extremo -> ...
        {"$graphLookup": {"from": "grafo", "startWith": "$nodo.es_un", "connectFromField": "es_un",
                          "connectToField": "_id", "as": "categorias", "depthField": "nivel"}},
        # acontecimientos relacionados (un salto)
        {"$graphLookup": {"from": "grafo", "startWith": "$nodo.relacionado_con", "connectFromField": "relacionado_con",
                          "connectToField": "_id", "as": "relacionados", "maxDepth": 0}},
        {"$project": {"titulo": 1, "acontecimiento": "$nodo.nombre",
                      "categorias": {"$map": {"input": {"$sortArray": {"input": "$categorias", "sortBy": {"nivel": 1}}},
                                              "in": "$$this._id"}},
                      "ver_tambien": "$relacionados.nombre"}},
    ]
    for d in col.aggregate(pipeline):
        print(f"     [{d['_id']}] {d['acontecimiento']}")
        print(f"         categorías : {' > '.join(d['categorias'])}")
        print(f"         ver también: {', '.join(d['ver_tambien']) or '-'}")

    # 4. Combinación lugar + taxonomía ------------------------------------------------------------------
    canarias = [n["_id"] for n in descendientes(grafo, "Canarias", "parte_de")] + ["Canarias"]
    pregunta = "evacuación de vecinos"
    print(f"\n4. «{pregunta}» en catástrofes naturales ocurridas en Canarias (dos recorridos del grafo):")
    mostrar(buscar(pregunta, {"$and": [{"lugares": {"$in": canarias}}, {"evento": {"$in": eventos}}]}))
    print("\nEl grafo vive en la misma base de datos que los vectores y el texto: una sola consulta, "
          "una sola copia de los datos y la misma seguridad.")


if __name__ == "__main__":
    main()
