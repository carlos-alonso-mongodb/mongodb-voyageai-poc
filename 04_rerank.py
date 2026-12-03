#!/usr/bin/env python3
"""
04_rerank.py — Reordenado sin GPU: rerankers de Voyage, $rerank nativo en MongoDB e instrucciones

El informe plantea "el reordenado con GPU". Con Voyage AI el reranker es un servicio:
no hay GPU que comprar ni que dimensionar.

  1. Compara sin reordenar, rerank-3-lite, rerank-3 y rerank-2.5 sobre la búsqueda híbrida
     (acierto, MRR y latencia por consulta). rerank-2.5 está en Legacy desde septiembre de 2026 y se
     retira en septiembre de 2027: rerank-3 es su sustituto.
  2. Prueba la etapa nativa $rerank (GA desde septiembre de 2026), que reordena dentro de la propia
     agregación de MongoDB, justo después de $rankFusion. Se activa en Project Settings > Native Reranking.
     Todavía no admite fijar la geografía: si el contenido debe procesarse en la UE, usad el apartado 1
     con la clave europea.
  3. Enseña el reordenado con instrucciones: el mismo reranker prioriza lo que pide el documentalista
     ("prioriza declaraciones", "solo material anterior a 2000"...) sin reentrenar nada.

Requisito: haber ejecutado antes 01_comparativa_modelos.py (reutiliza la colección `segmentos` y sus índices).
Uso:  python 04_rerank.py [--candidatos 30] [--k 5]
"""
from __future__ import annotations

import argparse
import time

from pymongo.errors import OperationFailure

from common import (Config, Vectorizador, cargar_consultas, cliente_voyage, conectar_mongo, etapa_rankfusion,
                    imprimir_tabla, indice_existente, metricas, reordenar, slug, titulo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="voyage-4-large")
    ap.add_argument("--rerankers", default="rerank-3-lite,rerank-3,rerank-2.5")
    ap.add_argument("--candidatos", type=int, default=30)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--dim", type=int, default=1024)
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vo = cliente_voyage(cfg)
    vect = Vectorizador(vo)
    col = db["segmentos"]
    idx_vec, idx_txt = indice_existente(col, "vs_segmentos"), indice_existente(col, "fts_segmentos")
    path = f"emb.{slug(args.modelo)}.ia"
    consultas = cargar_consultas()
    docs = {d["_id"]: d for d in col.find({}, {"titulo": 1, "anio": 1, "minutado_ia": 1, "tc_in": 1})}
    texto = {i: f"{d['titulo']} ({d['anio']}). {d['minutado_ia']}" for i, d in docs.items()}
    titulo(f"Reordenado · MongoDB {version} · candidatos: híbrida $rankFusion con {args.modelo}")

    # 1. Comparativa de rerankers ------------------------------------------------------------------
    qvs = vect.texto([q["consulta"] for q in consultas], args.modelo, "query", dim=args.dim)
    candidatos = {}
    for q, v in zip(consultas, qvs):
        candidatos[q["id"]] = [d["_id"] for d in col.aggregate([
            etapa_rankfusion(idx_vec, idx_txt, v, q["consulta"], path, "minutado_ia", args.candidatos),
            {"$limit": args.candidatos}, {"$project": {"_id": 1}}])]
    filas = [["Sin reordenar", *metricas(candidatos, consultas, args.k), "-", "-"]]
    for modelo in [m.strip() for m in args.rerankers.split(",") if m.strip()]:
        ranking, tokens, t0 = {}, 0, time.perf_counter()
        for q in consultas:
            orden, t = reordenar(vo, q["consulta"], [texto[i] for i in candidatos[q["id"]]], modelo)
            ranking[q["id"]] = [candidatos[q["id"]][i] for i, _ in orden]
            tokens += t
        ms = 1000 * (time.perf_counter() - t0) / len(consultas)
        filas.append([modelo, *metricas(ranking, consultas, args.k),
                      f"{ms:.0f} ms", f"{tokens / len(consultas):,.0f}".replace(",", ".")])
    print(f"1. Rerankers de Voyage sobre {args.candidatos} candidatos ({len(consultas)} consultas, minutado IA):\n")
    imprimir_tabla(["Reordenado", "Acierto@1", f"Acierto@{args.k}", "MRR@10", "Latencia/consulta",
                    "Tokens/consulta"], filas)

    # 2. $rerank nativo ------------------------------------------------------------------------------
    pregunta = "vecinos que lo han perdido todo"
    qv = vect.texto([pregunta], args.modelo, "query", dim=args.dim)[0]
    print(f"\n2. Etapa nativa $rerank después de $rankFusion: «{pregunta}»")
    pipeline = [
        etapa_rankfusion(idx_vec, idx_txt, qv, pregunta, path, "minutado_ia", args.candidatos),
        {"$rerank": {"query": {"text": pregunta}, "path": ["titulo", "minutado_ia"],
                     "numDocsToRerank": args.candidatos, "model": "rerank-3"}},
        {"$limit": 3},
        {"$project": {"titulo": 1, "tc_in": 1, "minutado_ia": 1, "score": {"$meta": "score"}}},
    ]
    try:
        for d in col.aggregate(pipeline):
            print(f"    {d['score']:.3f} [{d['_id']}] {d['titulo']}: {d['minutado_ia'][:80]}...")
        print("   Recuperación, fusión híbrida y reordenado en UNA sola consulta a la base de datos.")
    except OperationFailure as e:
        print(f"   $rerank no disponible en este proyecto ({str(e)[:160]}).\n"
              "   -> Un Project Owner puede activarlo en Atlas: Project Settings > Native Reranking.\n"
              "   -> Mientras tanto, el reordenado por API (apartado 1) da el mismo resultado.")

    # 3. Instrucciones -------------------------------------------------------------------------------
    print("\n3. Reordenado con instrucciones (rerank-3): misma búsqueda, distinta intención del documentalista")
    pruebas = [
        ("riada e inundaciones", None),
        ("riada e inundaciones", "Prioriza las declaraciones de personas afectadas (totales) frente a los planos generales."),
        ("riada e inundaciones", "Solo interesan imágenes de archivo anteriores al año 2000."),
    ]
    for consulta, instruccion in pruebas:
        qv = vect.texto([consulta], args.modelo, "query", dim=args.dim)[0]
        ids = [d["_id"] for d in col.aggregate([
            etapa_rankfusion(idx_vec, idx_txt, qv, consulta, path, "minutado_ia", args.candidatos),
            {"$limit": args.candidatos}, {"$project": {"_id": 1}}])]
        consulta_rr = f"{instruccion} {consulta}" if instruccion else consulta
        orden, _ = reordenar(vo, consulta_rr, [texto[i] for i in ids], "rerank-3")
        print(f"\n   Instrucción: {instruccion or '(ninguna)'}")
        for i, puntuacion in orden[:3]:
            d = docs[ids[i]]
            print(f"     {puntuacion:.3f} [{d['_id']}] ({d['anio']}) {d['minutado_ia'][:85]}...")


if __name__ == "__main__":
    main()
