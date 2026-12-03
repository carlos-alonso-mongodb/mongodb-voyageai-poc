#!/usr/bin/env python3
"""
07_multimodal.py — Buscar dentro de las imágenes (y del vídeo) con voyage-multimodal-3.5 + Atlas Vector Search

voyage-multimodal-3.5 pone texto, imágenes y vídeo en el MISMO espacio vectorial. Para un archivo
audiovisual eso significa buscar en los fotogramas clave aunque nadie los haya minutado.

  1. Descarga fotogramas de ejemplo (fotos reales de Wikimedia Commons con licencia libre)
     y los vectoriza como imágenes.
  2. Vectoriza también el minutado de esos programas con el mismo modelo: un único índice para todo.
  3. Texto -> imagen: consultas en español, inglés y catalán (evaluadas con su verdad-terreno).
  4. Imagen -> imagen: "buscar planos parecidos a este".
  5. Búsqueda unificada: una sola $vectorSearch devuelve segmentos de minutado y fotogramas.
  6. Entrada intercalada: el fotograma y el resumen de su programa en UN solo vector, frente a la imagen
     sola y al texto solo; y lo que cuesta cada fotograma según su resolución (count_usage).
  7. (Opcional) Vídeo: python 07_multimodal.py --video clip.mp4 --programa DANA24
     (MP4 de hasta 20 MB; con ffmpeg instalado el SDK lo optimiza: pip install "voyageai[video]")

Las imágenes no se guardan en el repositorio: se descargan al ejecutar y se conserva su autor y licencia.
Uso:  python 07_multimodal.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import requests
from PIL import Image
from pymongo import ReplaceOne

from common import (CACHE, DATA, Config, a_bindata, asegurar_indice, cargar_archivo, cliente_voyage,
                    conectar_mongo, esperar_indices, evaluar, imprimir_tabla, pct, titulo)

MODELO = "voyage-multimodal-3.5"
UA = {"User-Agent": "mongodb-voyageai-poc/1.0 (demo script; https://github.com)"}  # Wikimedia pide un UA descriptivo


def imagen(fotograma: dict) -> Image.Image:
    ruta = CACHE / "img" / f"{fotograma['id']}.jpg"
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(fotograma["url"], headers=UA, timeout=60)
        r.raise_for_status()
        ruta.write_bytes(r.content)
    return Image.open(ruta).convert("RGB")


def embeber(vo, entradas: list[list], tipo: str, lote: int = 8) -> list[list[float]]:
    """Cada entrada es una lista de piezas (texto, PIL.Image o Video) que forman UN vector."""
    vectores = []
    for i in range(0, len(entradas), lote):
        vectores += vo.multimodal_embed(inputs=entradas[i:i + lote], model=MODELO, input_type=tipo).embeddings
    return vectores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="ruta a un MP4 propio (opcional)")
    ap.add_argument("--programa", default="", help="programa al que pertenece el vídeo (opcional)")
    ap.add_argument("--consulta-video", default="", help="consulta para buscar el vídeo cargado")
    args = ap.parse_args()

    cfg = Config()
    _, db, version = conectar_mongo(cfg)
    vo = cliente_voyage(cfg)
    datos = json.loads((DATA / "fotogramas.json").read_text(encoding="utf-8"))
    fotogramas, consultas = datos["fotogramas"], datos["consultas"]
    titulo(f"Búsqueda multimodal con {MODELO} · MongoDB {version}")

    # 1-2. Vectorizar fotogramas (imagen) y minutado (texto) en el mismo espacio ------------------------
    imagenes = [imagen(f) for f in fotogramas]
    print(f"1. {len(imagenes)} fotogramas descargados (Wikimedia Commons, licencias CC)")
    v_img = embeber(vo, [[im] for im in imagenes], "document")
    programas = {f["programa_id"] for f in fotogramas}
    _, segmentos = cargar_archivo()
    segmentos = [s for s in segmentos if s["programa_id"] in programas]
    v_seg = embeber(vo, [[s["minutado_ia"]] for s in segmentos], "document", lote=64)
    print(f"2. Vectorizados {len(v_img)} fotogramas y {len(v_seg)} segmentos de minutado con el mismo modelo "
          f"({len(v_img[0])} dimensiones)")

    col = db["multimodal"]
    docs = [{"_id": f["id"], "tipo": "fotograma", "programa_id": f["programa_id"], "archivo": f["archivo"],
             "url": f["url"], "pagina": f.get("pagina"), "autor": f["autor"], "licencia": f["licencia"],
             "emb": a_bindata(v)} for f, v in zip(fotogramas, v_img)]
    docs += [{"_id": s["_id"], "tipo": "segmento", "programa_id": s["programa_id"], "texto": s["minutado_ia"],
              "tc_in": s["tc_in"], "emb": a_bindata(v)} for s, v in zip(segmentos, v_seg)]
    col.bulk_write([ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in docs])
    idx = asegurar_indice(col, "vs_multimodal", {"fields": [
        {"type": "vector", "path": "emb", "numDimensions": len(v_img[0]), "similarity": "cosine"},
        {"type": "filter", "path": "tipo"}, {"type": "filter", "path": "programa_id"},
        {"type": "filter", "path": "_id"}]}, tipo="vectorSearch")
    esperar_indices(col, [idx])

    def buscar(vector, limite=3, filtro=None):
        etapa = {"index": idx, "path": "emb", "queryVector": vector, "numCandidates": 100, "limit": limite}
        if filtro:  # prefiltro dentro del índice: por tipo de contenido, programa o _id
            etapa["filter"] = filtro
        return list(col.aggregate([{"$vectorSearch": etapa},
                                   {"$project": {"emb": 0}},
                                   {"$addFields": {"score": {"$meta": "vectorSearchScore"}}}]))

    # 3. Texto -> imagen -----------------------------------------------------------------------------
    v_q = embeber(vo, [[q["consulta"]] for q in consultas], "query", lote=64)
    ranking = {q["id"]: [d["_id"] for d in buscar(v, 10, {"tipo": "fotograma"})] for q, v in zip(consultas, v_q)}
    res = evaluar(ranking, consultas, 3)
    print(f"\n3. Texto -> imagen ({len(consultas)} consultas, sin ningún texto asociado a las imágenes):")
    imprimir_tabla(["Modelo", "Acierto@1", "Acierto@3", "MRR@10"],
                   [[MODELO, pct(res["acierto@1"]), pct(res["acierto@3"]), pct(res["mrr@10"])]])
    for q, v in list(zip(consultas, v_q))[:4] + [(consultas[9], v_q[9])]:
        top = buscar(v, 1, {"tipo": "fotograma"})[0]
        print(f"   «{q['consulta']}» -> {top['_id']} ({top['score']:.3f}) {top['archivo']} · {top['autor']}, {top['licencia']}")

    # 4. Imagen -> imagen ----------------------------------------------------------------------------
    ref = next(f for f in fotogramas if f["id"] == "IMG-LORCA11-2")
    v_ref = embeber(vo, [[imagen(ref)]], "query")[0]
    print(f"\n4. Imagen -> imagen: planos parecidos a {ref['archivo']}")
    for d in buscar(v_ref, 3, {"tipo": "fotograma", "_id": {"$ne": ref["id"]}}):
        print(f"   {d['score']:.3f} {d['_id']} {d['archivo']}")

    # 5. Búsqueda unificada ---------------------------------------------------------------------------
    pregunta = "coches destrozados por el agua y el barro"
    print(f"\n5. Una sola $vectorSearch sobre minutado + fotogramas: «{pregunta}»")
    for d in buscar(embeber(vo, [[pregunta]], "query")[0], 5, {"tipo": {"$in": ["segmento", "fotograma"]}}):
        detalle = d.get("archivo") or f"{d['tc_in']} {d.get('texto', '')[:70]}..."
        print(f"   {d['score']:.3f} [{d['tipo']:9s}] {d['_id']}: {detalle}")

    # 6. Fotograma + texto en un solo vector (entrada intercalada) -----------------------------------------
    resumen = {p["_id"]: p["resumen"] for p in cargar_archivo()[0]}
    variantes = {
        "fotograma_resumen": ("Resumen del programa + imagen (1 vector)",
                              [[resumen[f["programa_id"]], im] for f, im in zip(fotogramas, imagenes)]),
        "resumen": ("Solo el resumen del programa (texto)", [[resumen[f["programa_id"]]] for f in fotogramas]),
    }
    for tipo, (_, entradas) in variantes.items():
        vectores = embeber(vo, entradas, "document")
        col.bulk_write([ReplaceOne({"_id": f"{f['id']}·{tipo}"}, {
            "_id": f"{f['id']}·{tipo}", "tipo": tipo, "fotograma": f["id"], "programa_id": f["programa_id"],
            "archivo": f["archivo"], "emb": a_bindata(v)}, upsert=True) for f, v in zip(fotogramas, vectores)])
    for _ in range(60):  # el índice incorpora los documentos nuevos de forma asíncrona
        if all(len(buscar(v_q[0], 20, {"tipo": t})) == len(fotogramas) for t in variantes):
            break
        time.sleep(2)
    filas = []
    for nombre, tipo in [("Solo la imagen", "fotograma"), *[(n, t) for t, (n, _) in variantes.items()][::-1]]:
        rk = {q["id"]: [d.get("fotograma", d["_id"]) for d in buscar(v, 10, {"tipo": tipo})]
              for q, v in zip(consultas, v_q)}
        r = evaluar(rk, consultas, 3)
        filas.append([nombre, pct(r["acierto@1"]), pct(r["acierto@3"]), pct(r["mrr@10"])])
    print(f"\n6. Entrada intercalada: texto e imagen en un solo vector ({len(consultas)} consultas texto -> fotograma)")
    imprimir_tabla(["Qué se vectoriza de cada fotograma", "Acierto@1", "Acierto@3", "MRR@10"], filas)
    print("   Un solo vector por fotograma reúne lo que se ve y su contexto: mejor que cada parte por separado y\n"
          "   con la mitad de vectores en el índice que guardar imagen y texto por separado.")
    muestra = imagenes[0]
    print("   Tokens por fotograma según su resolución (count_usage, antes de enviar nada):")
    for ancho in (muestra.width, 640, 384):
        im = muestra.resize((ancho, round(ancho * muestra.height / muestra.width)))
        uso = vo.count_usage([[resumen[fotogramas[0]["programa_id"]], im]], model=MODELO)
        print(f"     {im.width}x{im.height}: {uso['image_pixels']:>9,} píxeles + {uso['text_tokens']} tokens de texto "
              f"= {uso['total_tokens']:>5,} tokens".replace(",", "."))

    # 7. Vídeo (opcional) ------------------------------------------------------------------------------
    if args.video:
        from voyageai.video_utils import Video

        try:  # con ffmpeg + pip install "voyageai[video]" el SDK ajusta resolución y fps al presupuesto de tokens
            video, modo = Video.from_path(args.video, model=MODELO, optimize=True), "optimizado con ffmpeg"
        except (ImportError, OSError):
            video, modo = Video.from_path(args.video, model=MODELO, optimize=False), "sin optimizar"
        r = vo.multimodal_embed(inputs=[[video]], model=MODELO, input_type="document")
        vid_id = f"VID-{args.programa or 'X'}-{hashlib.sha1(args.video.encode()).hexdigest()[:6]}"
        col.replace_one({"_id": vid_id}, {"_id": vid_id, "tipo": "video", "programa_id": args.programa,
                                          "archivo": args.video, "emb": a_bindata(r.embeddings[0])}, upsert=True)
        print(f"\n7. Vídeo {args.video} vectorizado ({modo}, {r.total_tokens} tokens) y guardado como {vid_id}")
        if args.consulta_video:
            qv = embeber(vo, [[args.consulta_video]], "query")[0]
            for _ in range(30):  # Atlas indexa el documento nuevo en segundos
                if buscar(qv, 1, {"_id": vid_id}):
                    break
                time.sleep(1)
            print(f"   «{args.consulta_video}» entre el material visual (vídeos y fotogramas):")
            for d in buscar(qv, 4, {"tipo": {"$in": ["video", "fotograma"]}}):
                print(f"   {d['score']:.3f} [{d['tipo']:9s}] {d['_id']} {d.get('archivo', '')}")


if __name__ == "__main__":
    main()
