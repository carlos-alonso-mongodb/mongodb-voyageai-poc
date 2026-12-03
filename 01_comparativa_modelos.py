#!/usr/bin/env python3
"""
01_comparativa_modelos.py — Comparativa de modelos de Voyage AI sobre MongoDB Atlas  (Script 1)

Reproduce la comparativa "El modelo de IA se elige con datos" con los modelos de Voyage AI
servidos por API, directamente sobre el clúster de Atlas:

  · Solo significado (IA)  -> $vectorSearch sobre el minutado generado por IA
  · Híbrida (IA)           -> $rankFusion ($vectorSearch + $search) sobre el minutado de IA
  · Híbrida (manual)       -> $rankFusion sobre el minutado manual de documentalista
  · + rerank               -> la híbrida reordenada con rerank-3 de Voyage (sin GPU propia)

Pasos:
  1. Lee el .env y conecta con Atlas y con la API de modelos de Voyage AI.
  2. Carga el dataset (data/archivo_audiovisual.json): un documento por segmento con código de tiempo.
  3. Vectoriza el minutado IA y el manual con cada modelo (voyage-4-large, voyage-4, voyage-4-lite).
  4. Guarda los segmentos con sus vectores (BinData float32) en la colección `segmentos`.
  5. Crea un índice de Vector Search y otro de Atlas Search (analizador español) y espera a que estén listos.
  6. Lanza una consulta de ejemplo y enseña los resultados con su código de tiempo.
  7. Evalúa las consultas de data/consultas.json y saca una tabla como la del informe.

Uso:
  python 01_comparativa_modelos.py                          # todo con los valores por defecto
  python 01_comparativa_modelos.py --modelos voyage-4-large --k 10
  python 01_comparativa_modelos.py --sin-rerank             # sin reordenado
  python 01_comparativa_modelos.py --con-nano               # añade voyage-4-nano en local (pip install "voyageai[local]")
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

from pymongo import ReplaceOne

from common import (Config, Vectorizador, a_bindata, asegurar_indice, cargar_archivo, cargar_consultas,
                    cliente_voyage, conectar_mongo, esperar_indices, evaluar, explicar_error_voyage,
                    imprimir_tabla, pct, reordenar, slug, titulo)

CAMPOS = {"ia": "minutado_ia", "manual": "minutado_manual"}


# --------------------------------------------------------------------------- consultas a MongoDB
def busqueda_semantica(col, indice, vector, path, limite):
    """Solo significado: búsqueda vectorial aproximada (HNSW) con $vectorSearch."""
    return [d["_id"] for d in col.aggregate([
        {"$vectorSearch": {"index": indice, "path": path, "queryVector": vector,
                           "numCandidates": max(150, limite * 15), "limit": limite}},
        {"$project": {"_id": 1}},
    ])]


def busqueda_hibrida(col, indice_vec, indice_txt, vector, texto, path_vec, campo_txt, limite):
    """Híbrida nativa: $rankFusion combina por rango (RRF) la búsqueda vectorial y la léxica en una sola consulta."""
    return [d["_id"] for d in col.aggregate([
        {"$rankFusion": {
            "input": {"pipelines": {
                "semantica": [{"$vectorSearch": {"index": indice_vec, "path": path_vec, "queryVector": vector,
                                                 "numCandidates": max(150, limite * 15), "limit": limite}}],
                "lexica": [{"$search": {"index": indice_txt, "text": {"query": texto, "path": campo_txt}}},
                           {"$limit": limite}],
            }},
            "combination": {"weights": {"semantica": 1, "lexica": 1}},
        }},
        {"$limit": limite},
        {"$project": {"_id": 1}},
    ])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", default="voyage-4-large,voyage-4,voyage-4-lite",
                    help="modelos de embeddings de la API separados por comas")
    ap.add_argument("--dim", type=int, default=1024, help="dimensiones del vector (256, 512, 1024 o 2048)")
    ap.add_argument("--k", type=int, default=1,
                    help="acierto@k: el relevante debe estar entre los k primeros (con el dataset de ejemplo, "
                         "pequeño, k=1 es lo que discrimina; con vuestro corpus probad 5 o 10)")
    ap.add_argument("--rerank", default="rerank-3", help="modelo de reordenado de Voyage (rerank-3, rerank-3-lite...)")
    ap.add_argument("--sin-rerank", action="store_true", help="no aplicar reordenado")
    ap.add_argument("--candidatos", type=int, default=30, help="candidatos de la híbrida que se pasan al reranker")
    ap.add_argument("--con-nano", action="store_true",
                    help="añade voyage-4-nano ejecutado en local (requiere pip install \"voyageai[local]\")")
    ap.add_argument("--consulta", default="vecinos limpiando barro de sus casas después de la riada",
                    help="consulta de ejemplo del paso 6")
    ap.add_argument("--reset", action="store_true", help="borra la colección antes de cargar")
    args = ap.parse_args()

    # 1. Conexiones ------------------------------------------------------------------------------
    titulo("1. Conexión con MongoDB Atlas y con la API de modelos de Voyage AI")
    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vo = cliente_voyage(cfg)
    print(f"MongoDB {version} | base de datos '{cfg.db_name}' | "
          f"API de Voyage: {cfg.voyage_base_url or 'por defecto según la clave'}")

    # 2. Datos -----------------------------------------------------------------------------------
    titulo("2. Carga del dataset de ejemplo")
    programas, segmentos = cargar_archivo()
    consultas = cargar_consultas()
    print(f"{len(programas)} programas, {len(segmentos)} segmentos con código de tiempo y {len(consultas)} consultas")

    # 3. Vectorización ---------------------------------------------------------------------------
    titulo("3. Vectorización del minutado (IA y manual) con cada modelo")
    vect = Vectorizador(vo)
    modelos = [m.strip() for m in args.modelos.split(",") if m.strip()]
    if args.con_nano:
        modelos.append("voyage-4-nano")
    tiempos, activos = {}, []
    if "voyage-4-nano" in modelos:
        try:  # carga el modelo local antes de cronometrar (la primera vez lo descarga de Hugging Face)
            vo.embed(["calentamiento"], model="voyage-4-nano", input_type="document", output_dimension=args.dim)
        except ImportError:
            pass
    for modelo in modelos:
        t0, s0 = time.perf_counter(), vect.segundos
        try:
            vectores = {c: vect.texto([s[campo] for s in segmentos], modelo, "document", dim=args.dim)
                        for c, campo in CAMPOS.items()}
        except ImportError:
            print(f"  ! {modelo}: falta instalar los extras locales -> pip install \"voyageai[local]\". Se omite.")
            continue
        except Exception as e:  # noqa: BLE001 - se informa y se sigue con el resto de modelos
            print(f"  ! {modelo}: {explicar_error_voyage(e)}")
            continue
        for i, s in enumerate(segmentos):
            s.setdefault("emb", {})[slug(modelo)] = {c: a_bindata(vectores[c][i]) for c in CAMPOS}
        api = vect.segundos - s0
        tiempos[modelo] = f"{api:.1f} s" if api > 0.05 else "caché"
        activos.append(modelo)
        print(f"  {modelo:16s} {2 * len(segmentos)} textos -> {args.dim} dimensiones ({tiempos[modelo]}, "
              f"{time.perf_counter() - t0:.1f} s en total)")
    if not activos:
        raise SystemExit("No se ha podido vectorizar con ningún modelo: revisa el .env (VOYAGE_API y ENDPOINT).")
    print(f"Tokens consumidos en esta ejecución: {vect.tokens:,}".replace(",", "."))

    # 4. Carga en MongoDB ------------------------------------------------------------------------
    titulo("4. Carga de los segmentos (documento + vectores) en MongoDB")
    col = db["segmentos"]
    if args.reset:
        col.drop()
    col.bulk_write([ReplaceOne({"_id": s["_id"]}, s, upsert=True) for s in segmentos])
    db["programas"].bulk_write([ReplaceOne({"_id": p["_id"]}, p, upsert=True) for p in programas])
    print(f"Colección '{col.name}': {col.count_documents({})} documentos (texto, metadatos y vectores en el mismo documento)")

    # 5. Índices ---------------------------------------------------------------------------------
    titulo("5. Índices de Vector Search y de Atlas Search")
    campos_vec = [{"type": "vector", "path": f"emb.{slug(m)}.{c}", "numDimensions": args.dim, "similarity": "cosine"}
                  for m in activos for c in CAMPOS]
    # campos de filtro: permiten prefiltrar la búsqueda vectorial por metadatos (programa, año, lugar...)
    campos_vec += [{"type": "filter", "path": p} for p in ("programa_id", "genero", "anio", "lugares", "evento")]
    indice_vec = asegurar_indice(col, "vs_segmentos", {"fields": campos_vec}, tipo="vectorSearch")
    indice_txt = asegurar_indice(col, "fts_segmentos", {"mappings": {"dynamic": False, "fields": {
        "minutado_ia": {"type": "string", "analyzer": "lucene.spanish"},
        "minutado_manual": {"type": "string", "analyzer": "lucene.spanish"},
    }}}, tipo="search")
    esperar_indices(col, [indice_vec, indice_txt])
    print(f"Listos: '{indice_vec}' (vectorial, {len(activos) * 2} campos) y '{indice_txt}' (texto, lucene.spanish)")

    textos = {s["_id"]: s for s in segmentos}

    def con_rerank(consulta, ids, campo):
        orden, _ = reordenar(vo, consulta, [textos[i][campo] for i in ids], args.rerank)
        return [ids[i] for i, _ in orden]

    # 6. Consulta de ejemplo -----------------------------------------------------------------------
    principal = activos[0]
    titulo(f"6. Consulta de ejemplo con {principal}: «{args.consulta}»")
    qv = vect.texto([args.consulta], principal, "query", dim=args.dim)[0]
    path_ia = f"emb.{slug(principal)}.ia"
    resultados = {
        "Solo significado": busqueda_semantica(col, indice_vec, qv, path_ia, 3),
        "Híbrida ($rankFusion)": busqueda_hibrida(col, indice_vec, indice_txt, qv, args.consulta, path_ia,
                                                  "minutado_ia", args.candidatos)[:3],
    }
    if not args.sin_rerank:
        candidatos = busqueda_hibrida(col, indice_vec, indice_txt, qv, args.consulta, path_ia,
                                      "minutado_ia", args.candidatos)
        resultados[f"Híbrida + {args.rerank}"] = con_rerank(args.consulta, candidatos, "minutado_ia")[:3]
    for nombre, ids in resultados.items():
        print(f"\n  {nombre}")
        for i in ids:
            s = textos[i]
            print(f"    [{s['_id']}] {s['tc_in']}-{s['tc_out']} · {s['titulo']} ({s['fecha_emision']:%Y})")
            print(f"        {s['minutado_ia'][:150]}...")

    # 7. Evaluación ------------------------------------------------------------------------------
    titulo(f"7. Evaluación con {len(consultas)} consultas (acierto@{args.k})")
    configuraciones = [(m, m, m) for m in activos]  # (nombre, modelo de documentos, modelo de consultas)
    if "voyage-4-large" in activos:
        # Espacio de embeddings compartido de la serie voyage-4: documentos con el modelo grande,
        # consultas con uno más ligero (o con voyage-4-nano en local), sin revectorizar el archivo.
        for ligero in ("voyage-4-lite", "voyage-4-nano"):
            if ligero in activos:
                configuraciones.append((f"docs voyage-4-large + consultas {ligero}", "voyage-4-large", ligero))

    columnas = [("Solo significado (IA)", "sem", "ia"), ("Híbrida (IA)", "hib", "ia"), ("Híbrida (manual)", "hib", "manual")]
    if not args.sin_rerank:
        columnas += [("Híbrida+rerank (IA)", "rr", "ia"), ("Híbrida+rerank (manual)", "rr", "manual")]

    filas, filas_mrr, detalle = [], [], {}
    for nombre, m_docs, m_cons in configuraciones:
        print(f"  evaluando {nombre} ...", flush=True)
        qvs = vect.texto([q["consulta"] for q in consultas], m_cons, "query", dim=args.dim)
        rankings = defaultdict(dict)
        for q, v in zip(consultas, qvs):
            for c, campo in CAMPOS.items():
                path = f"emb.{slug(m_docs)}.{c}"
                if c == "ia":
                    rankings[("sem", c)][q["id"]] = busqueda_semantica(col, indice_vec, v, path, 10)
                hib = busqueda_hibrida(col, indice_vec, indice_txt, v, q["consulta"], path, campo, args.candidatos)
                rankings[("hib", c)][q["id"]] = hib
                if not args.sin_rerank:
                    rankings[("rr", c)][q["id"]] = con_rerank(q["consulta"], hib, campo)
        fila, fila_mrr = [nombre, tiempos.get(m_docs, "-")], [nombre]
        for _, modo, c in columnas:
            res = evaluar(rankings[(modo, c)], consultas, args.k)
            fila.append(pct(res[f"acierto@{args.k}"]))
            fila_mrr.append(pct(res["mrr@10"]))
        filas.append(fila)
        filas_mrr.append(fila_mrr)
        detalle[nombre] = rankings

    posicion = "en primera posición" if args.k == 1 else f"entre los {args.k} primeros"
    print(f"\nAcierto@{args.k} (% de consultas con el segmento correcto {posicion}):\n")
    imprimir_tabla(["Modelo", "Vectorización"] + [c[0] for c in columnas], filas, columnas_texto=1)
    print("\nMRR@10 (premia que el correcto salga cuanto más arriba mejor):\n")
    imprimir_tabla(["Modelo"] + [c[0] for c in columnas], filas_mrr, columnas_texto=1)

    # Desglose por tipo de consulta de la mejor columna disponible
    modo_final = ("rr", "ia") if not args.sin_rerank else ("hib", "ia")
    tipos = sorted({q["tipo"] for q in consultas})
    print(f"\nDesglose por tipo de consulta ({'Híbrida+rerank' if modo_final[0] == 'rr' else 'Híbrida'} sobre minutado IA, acierto@{args.k}):")
    filas_tipo = []
    for nombre, rankings in detalle.items():
        fila = [nombre]
        for t in tipos:
            sub = [q for q in consultas if q["tipo"] == t]
            fila.append(pct(evaluar(rankings[modo_final], sub, args.k)[f"acierto@{args.k}"]))
        filas_tipo.append(fila)
    imprimir_tabla(["Modelo"] + [f"{t} ({sum(q['tipo'] == t for q in consultas)})" for t in tipos], filas_tipo)
    print("\nSiguiente paso: sustituye data/*.json por vuestros datos y consultas, y prueba los scripts 02+ "
          "(contexto, reranking nativo, autoembedding, tesauro, grafo, multimodal, cuantización).")


if __name__ == "__main__":
    main()
