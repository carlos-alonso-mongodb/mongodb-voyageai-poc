#!/usr/bin/env python3
"""
02_contexto.py — ¿Frase o tramo de 30 segundos? Embeddings contextualizados con voyage-context-4

El dilema del informe: vectorizar cada frase da precisión temporal pero pierde contexto
("Una vecina: 'Lo hemos perdido todo'" ¿de qué catástrofe es?); vectorizar tramos largos
recupera contexto pero el resultado ya no apunta al momento exacto.

voyage-context-4 resuelve las dos cosas: cada segmento conserva su propio vector (y su código
de tiempo), pero ese vector se calcula "viendo" el programa completo.

Compara, con la misma búsqueda vectorial de MongoDB:
  A. Segmento suelto (voyage-4-large)                    -> como en la prueba del informe
  B. Tramo de ~80 s (2 segmentos, voyage-4-large)        -> la alternativa de los 30 s
  C. Segmento con el título del programa delante         -> "truco" habitual de enriquecimiento
  D. Segmento contextualizado (voyage-context-4)         -> contexto del programa sin perder precisión
  E. D + rerank-3 sobre "título + segmento"              -> la combinación recomendada

Uso:  python 02_contexto.py [--k 5] [--dim 1024]
"""
from __future__ import annotations

import argparse
from statistics import mean

from pymongo import ReplaceOne

from common import (Config, Vectorizador, a_bindata, asegurar_indice, cargar_archivo, cargar_consultas,
                    cliente_voyage, conectar_mongo, esperar_indices, evaluar, imprimir_tabla, pct,
                    reordenar, segundos, titulo)


def buscar(col, indice, path, vector, limite=10):
    return [d for d in col.aggregate([
        {"$vectorSearch": {"index": indice, "path": path, "queryVector": vector,
                           "numCandidates": 200, "limit": limite}},
        {"$project": {"segmentos": 1, "tc_in": 1, "tc_out": 1}},
    ])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--modelo", default="voyage-4-large", help="modelo estándar para A, B y C")
    ap.add_argument("--contexto", default="voyage-context-4", help="modelo contextualizado para D y E")
    ap.add_argument("--rerank", default="rerank-3")
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vo = cliente_voyage(cfg)
    vect = Vectorizador(vo)
    programas, segmentos = cargar_archivo()
    consultas = cargar_consultas()
    por_programa = {p["_id"]: [s for s in segmentos if s["programa_id"] == p["_id"]] for p in programas}
    titulo(f"Embeddings contextualizados · MongoDB {version} · {len(segmentos)} segmentos de {len(programas)} programas")

    # --- Vectorización de las cuatro variantes -------------------------------------------------
    textos = [s["minutado_ia"] for s in segmentos]
    con_titulo = [f"{s['titulo']} ({s['fecha_emision']:%d/%m/%Y}). {s['minutado_ia']}" for s in segmentos]
    emb_suelto = vect.texto(textos, args.modelo, "document", dim=args.dim)
    emb_titulo = vect.texto(con_titulo, args.modelo, "document", dim=args.dim)
    # voyage-context-4: un "documento" = la lista ordenada de los segmentos de un programa
    docs_ctx = [[s["minutado_ia"] for s in segs] for segs in por_programa.values()]
    emb_ctx_prog = vect.contextualizado(docs_ctx, args.contexto, "document", dim=args.dim)
    emb_ctx = {s["_id"]: v for segs, vs in zip(por_programa.values(), emb_ctx_prog) for s, v in zip(segs, vs)}

    # Tramos: 2 segmentos consecutivos del mismo programa (~80 s)
    tramos = []
    for pid, segs in por_programa.items():
        for i in range(0, len(segs), 2):
            grupo = segs[i:i + 2]
            tramos.append({"_id": f"{pid}-T{i // 2 + 1}", "programa_id": pid, "segmentos": [s["_id"] for s in grupo],
                           "tc_in": grupo[0]["tc_in"], "tc_out": grupo[-1]["tc_out"],
                           "texto": " ".join(s["minutado_ia"] for s in grupo)})
    emb_tramos = vect.texto([t["texto"] for t in tramos], args.modelo, "document", dim=args.dim)
    print(f"Vectorizado: {len(segmentos)} segmentos x 3 variantes y {len(tramos)} tramos "
          f"({vect.tokens:,} tokens nuevos)".replace(",", "."))

    # --- MongoDB: una colección por granularidad, todas las variantes en el mismo documento -----
    col_seg, col_tramos = db["contexto_segmentos"], db["contexto_tramos"]
    col_seg.bulk_write([ReplaceOne({"_id": s["_id"]}, {
        "_id": s["_id"], "programa_id": s["programa_id"], "segmentos": [s["_id"]], "tc_in": s["tc_in"], "tc_out": s["tc_out"],
        "texto": s["minutado_ia"],
        "emb": {"suelto": a_bindata(a), "titulo": a_bindata(b), "contexto": a_bindata(emb_ctx[s["_id"]])},
    }, upsert=True) for s, a, b in zip(segmentos, emb_suelto, emb_titulo)])
    col_tramos.bulk_write([ReplaceOne({"_id": t["_id"]}, {**t, "emb": a_bindata(e)}, upsert=True)
                           for t, e in zip(tramos, emb_tramos)])
    vec = lambda path: {"type": "vector", "path": path, "numDimensions": args.dim, "similarity": "cosine"}  # noqa: E731
    idx_seg = asegurar_indice(col_seg, "vs_contexto", {"fields": [vec("emb.suelto"), vec("emb.titulo"), vec("emb.contexto")]},
                              tipo="vectorSearch")
    idx_tramos = asegurar_indice(col_tramos, "vs_tramos", {"fields": [vec("emb")]}, tipo="vectorSearch")
    esperar_indices(col_seg, [idx_seg])
    esperar_indices(col_tramos, [idx_tramos])

    # --- Consultas -----------------------------------------------------------------------------
    preguntas = [q["consulta"] for q in consultas]
    q_std = vect.texto(preguntas, args.modelo, "query", dim=args.dim)
    q_ctx = [v[0] for v in vect.contextualizado([[p] for p in preguntas], args.contexto, "query", dim=args.dim)]
    texto_rerank = {s["_id"]: f"{s['titulo']} ({s['fecha_emision']:%Y}). {s['minutado_ia']}" for s in segmentos}
    duracion = {s["_id"]: segundos(s["tc_out"]) - segundos(s["tc_in"]) for s in segmentos}

    variantes = {
        "A. Segmento suelto": (col_seg, idx_seg, "emb.suelto", q_std),
        "B. Tramo de 2 segmentos": (col_tramos, idx_tramos, "emb", q_std),
        "C. Segmento + título del programa": (col_seg, idx_seg, "emb.titulo", q_std),
        f"D. Segmento contextualizado ({args.contexto})": (col_seg, idx_seg, "emb.contexto", q_ctx),
    }
    rankings, duraciones = {}, {}
    for nombre, (col, idx, path, qvs) in variantes.items():
        rankings[nombre], durs = {}, []
        for q, v in zip(consultas, qvs):
            res = buscar(col, idx, path, v, 30 if nombre.startswith("D") else 10)
            # un tramo "acierta" si contiene el segmento relevante: lo representamos por sus segmentos
            ids = []
            for d in res:
                if len(d["segmentos"]) > 1 and any(x in q["relevantes"] for x in d["segmentos"]):
                    ids.append(next(x for x in d["segmentos"] if x in q["relevantes"]))
                else:
                    ids.append(d["segmentos"][0])
            rankings[nombre][q["id"]] = ids
            if res:
                durs.append(segundos(res[0]["tc_out"]) - segundos(res[0]["tc_in"]))
        duraciones[nombre] = mean(durs)
    nombre_e = f"E. D + {args.rerank} (título + segmento)"
    rankings[nombre_e] = {}
    for q in consultas:
        candidatos = rankings[f"D. Segmento contextualizado ({args.contexto})"][q["id"]]
        orden, _ = reordenar(vo, q["consulta"], [texto_rerank[i] for i in candidatos], args.rerank)
        rankings[nombre_e][q["id"]] = [candidatos[i] for i, _ in orden]
        duraciones.setdefault(nombre_e, [])
        duraciones[nombre_e].append(duracion[rankings[nombre_e][q["id"]][0]])
    duraciones[nombre_e] = mean(duraciones[nombre_e])

    # --- Resultados ------------------------------------------------------------------------------
    ctx = [q for q in consultas if q["tipo"] == "contexto"]
    filas = []
    for nombre, r in rankings.items():
        total, solo_ctx = evaluar(r, consultas, args.k), evaluar(r, ctx, args.k)
        filas.append([nombre, pct(total["acierto@1"]), pct(total[f"acierto@{args.k}"]), pct(total["mrr@10"]),
                      pct(solo_ctx["acierto@1"]), pct(solo_ctx[f"acierto@{args.k}"]), f"{duraciones[nombre]:.0f} s"])
    print()
    imprimir_tabla(["Variante", "Acierto@1", f"Acierto@{args.k}", "MRR@10",
                    f"Contexto: @1 ({len(ctx)})", f"Contexto: @{args.k}", "Duración resultado"], filas)

    ejemplo = next(q for q in consultas if q["id"] == "Q15")
    print(f"\nEjemplo «{ejemplo['consulta']}» (correcto: {ejemplo['relevantes'][0]})")
    for nombre in ("A. Segmento suelto", f"D. Segmento contextualizado ({args.contexto})"):
        print(f"  {nombre}: {', '.join(rankings[nombre][ejemplo['id']][:3])}")
    print("\nLectura: con voyage-context-4 cada segmento mantiene su código de tiempo exacto, pero su vector "
          "incorpora el contexto del programa; no hace falta elegir entre frase y tramo.")


if __name__ == "__main__":
    main()
