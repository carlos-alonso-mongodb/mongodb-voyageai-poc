"""
common.py — utilidades compartidas por los scripts de la POC MongoDB Atlas + Voyage AI.

Agrupa lo "aburrido" para que cada script se lea de arriba abajo:
  · lectura del .env (MONGO_URI, VOYAGE_API, ENDPOINT)
  · clientes de MongoDB y de Voyage AI (con el endpoint correcto para claves de Atlas con ámbito UE)
  · carga del dataset de ejemplo (data/)
  · vectorización por lotes con caché en disco (.cache/) para no pagar dos veces lo mismo
  · creación de índices de Atlas Search / Vector Search y espera hasta que estén listos
  · métricas de evaluación (acierto@k, MRR) y tablas por consola
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import pickle
import re
import sys
import time
from datetime import datetime

from dotenv import find_dotenv, load_dotenv

RAIZ = pathlib.Path(__file__).resolve().parent
DATA = RAIZ / "data"
CACHE = RAIZ / ".cache"

# Las claves de modelos creadas en Atlas con ámbito geográfico solo funcionan contra su endpoint.
ENDPOINTS_POR_PREFIJO = {
    "al-eu-": "https://eu.ai.mongodb.com/v1",
    "al-us-": "https://us.ai.mongodb.com/v1",
    "al-aws-": "https://aws.ai.mongodb.com/v1",
}


# --------------------------------------------------------------------------- configuración
def _env(*nombres: str, defecto: str | None = None) -> str | None:
    for nombre in nombres:
        valor = os.getenv(nombre)
        if valor and valor.strip():
            return valor.strip()
    return defecto


def normalizar_endpoint(endpoint: str | None, clave: str) -> str | None:
    """Devuelve la base_url de la API de modelos.

    ENDPOINT admite 'eu.ai.mongodb.com', 'https://eu.ai.mongodb.com' o 'https://eu.ai.mongodb.com/v1'.
    Si no se indica, se deduce del prefijo de la clave; si tampoco, decide el SDK
    (claves 'al-' -> ai.mongodb.com; resto -> api.voyageai.com).
    """
    if endpoint:
        ep = endpoint.strip().rstrip("/")
        if not ep.startswith("http"):
            ep = "https://" + ep
        if not ep.endswith("/v1"):
            ep += "/v1"
        return ep
    for prefijo, url in ENDPOINTS_POR_PREFIJO.items():
        if clave.startswith(prefijo):
            return url
    return None


class Config:
    """Lee el .env: primero el de la carpeta de los scripts y, si no existe, el más cercano al directorio actual."""

    def __init__(self) -> None:
        if not load_dotenv(RAIZ / ".env"):
            load_dotenv(find_dotenv(usecwd=True))
        self.mongo_uri = _env("MONGO_URI", "MONGODB_URI")
        self.voyage_key = _env("VOYAGE_API", "VOYAGE_API_KEY")
        self.db_name = _env("MONGO_DB", defecto="poc_voyageai")
        faltan = [n for n, v in (("MONGO_URI", self.mongo_uri), ("VOYAGE_API", self.voyage_key)) if not v]
        if faltan:
            sys.exit(f"Faltan variables en el .env: {', '.join(faltan)}. "
                     "Copia .env.example a .env y complétalo con vuestros datos.")
        self.voyage_base_url = normalizar_endpoint(
            _env("ENDPOINT", "VOYAGE_ENDPOINT", "VOYAGE_BASE_URL"), self.voyage_key)


def conectar_mongo(cfg: Config):
    from pymongo import MongoClient

    cliente = MongoClient(cfg.mongo_uri, appname="mongodb-voyageai-poc", serverSelectionTimeoutMS=20000)
    version = cliente.server_info()["version"]
    return cliente, cliente[cfg.db_name], version


def cliente_voyage(cfg: Config):
    import voyageai

    # max_retries reintenta automáticamente ante 429 (límite de peticiones) y 503.
    return voyageai.Client(api_key=cfg.voyage_key, base_url=cfg.voyage_base_url, max_retries=6, timeout=120)


def explicar_error_voyage(error: Exception) -> str:
    texto = str(error)
    if "geography" in texto or "scope" in texto:
        return (texto + "\n  -> La clave tiene ámbito geográfico. Indica en el .env el endpoint que corresponde, "
                "p. ej. ENDPOINT=eu.ai.mongodb.com")
    if "not supported" in texto:
        return texto + "\n  -> Ese modelo no está disponible para esta clave/endpoint."
    return texto


# --------------------------------------------------------------------------- datos
def slug(modelo: str) -> str:
    """'voyage-4-large' -> 'voyage_4_large' (nombre de campo cómodo en MongoDB)."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", modelo).strip("_")


def cargar_archivo():
    """Devuelve (programas, segmentos). Cada segmento hereda los metadatos de su programa."""
    datos = json.loads((DATA / "archivo_audiovisual.json").read_text(encoding="utf-8"))
    programas, segmentos = [], []
    for p in datos["programas"]:
        fecha = datetime.fromisoformat(p["fecha_emision"])
        prog = {k: v for k, v in p.items() if k != "segmentos"}
        prog.update({"_id": p["programa_id"], "fecha_emision": fecha, "segmentos": [s["id"] for s in p["segmentos"]]})
        programas.append(prog)
        for orden, s in enumerate(p["segmentos"], start=1):
            segmentos.append({
                "_id": s["id"], "programa_id": p["programa_id"], "orden": orden,
                "titulo": p["titulo"], "serie": p["serie"], "genero": p["genero"], "canal": p["canal"],
                "fecha_emision": fecha, "anio": fecha.year, "evento": p["evento"],
                "lugares": p["lugares"], "temas": p["temas"],
                "tc_in": s["tc_in"], "tc_out": s["tc_out"],
                "minutado_ia": s["minutado_ia"], "minutado_manual": s["minutado_manual"],
            })
    return programas, segmentos


def cargar_consultas():
    return json.loads((DATA / "consultas.json").read_text(encoding="utf-8"))["consultas"]


def segundos(tc: str) -> int:
    """'00:01:15' -> 75"""
    h, m, s = (int(x) for x in tc.split(":"))
    return h * 3600 + m * 60 + s


def a_bindata(vector):
    """Vector -> BSON BinData float32: ocupa ~3 veces menos que un array de doubles y Vector Search lo indexa igual."""
    from bson.binary import Binary, BinaryVectorDtype

    return Binary.from_vector([float(x) for x in vector], BinaryVectorDtype.FLOAT32)


# --------------------------------------------------------------------------- Voyage AI
class Vectorizador:
    """Vectoriza con Voyage AI por lotes, con caché en disco y contadores de tokens/tiempo."""

    def __init__(self, vo) -> None:
        self.vo = vo
        self.tokens = 0
        self.segundos = 0.0
        CACHE.mkdir(exist_ok=True)

    @staticmethod
    def _ruta(nombre: str) -> pathlib.Path:
        return CACHE / (hashlib.sha1(nombre.encode()).hexdigest()[:20] + ".pkl")

    def texto(self, textos: list[str], modelo: str, tipo: str, dim: int | None = None,
              dtype: str | None = None, lote: int = 128) -> list[list[float]]:
        """tipo = 'document' para el archivo, 'query' para las consultas (Voyage antepone el prompt adecuado)."""
        ruta = self._ruta(f"embed|{modelo}|{tipo}|{dim}|{dtype}")
        cache = pickle.loads(ruta.read_bytes()) if ruta.exists() else {}
        claves = [hashlib.sha1(t.encode()).hexdigest() for t in textos]
        pendientes = list({c: t for c, t in zip(claves, textos) if c not in cache}.items())
        for i in range(0, len(pendientes), lote):
            bloque = pendientes[i:i + lote]
            t0 = time.perf_counter()
            # 'voyage-4-nano' se ejecuta en local (pesos abiertos) si está instalado voyageai[local]
            r = self.vo.embed([t for _, t in bloque], model=modelo, input_type=tipo,
                              output_dimension=dim, output_dtype=dtype)
            self.segundos += time.perf_counter() - t0
            self.tokens += r.total_tokens or 0
            for (c, _), e in zip(bloque, r.embeddings):
                cache[c] = e
        if pendientes:
            ruta.write_bytes(pickle.dumps(cache))
        return [cache[c] for c in claves]

    def contextualizado(self, documentos: list[list[str]], modelo: str = "voyage-context-4",
                        tipo: str = "document", dim: int | None = None, lote: int = 16) -> list[list[list[float]]]:
        """Embeddings contextualizados: cada documento es la lista ordenada de sus fragmentos y cada
        fragmento recibe un vector que 'sabe' de qué documento forma parte. Para consultas: [[consulta], ...]."""
        ruta = self._ruta(f"ctx|{modelo}|{tipo}|{dim}")
        cache = pickle.loads(ruta.read_bytes()) if ruta.exists() else {}
        claves = [hashlib.sha1(json.dumps(d, ensure_ascii=False).encode()).hexdigest() for d in documentos]
        pendientes = list({c: d for c, d in zip(claves, documentos) if c not in cache}.items())
        for i in range(0, len(pendientes), lote):
            bloque = pendientes[i:i + lote]
            t0 = time.perf_counter()
            r = self.vo.contextualized_embed(inputs=[d for _, d in bloque], model=modelo,
                                             input_type=tipo, output_dimension=dim)
            self.segundos += time.perf_counter() - t0
            self.tokens += r.total_tokens or 0
            for (c, _), res in zip(bloque, r.results):
                cache[c] = res.embeddings
        if pendientes:
            ruta.write_bytes(pickle.dumps(cache))
        return [cache[c] for c in claves]


def reordenar(vo, consulta: str, documentos: list[str], modelo: str, top_k: int | None = None):
    """Reranker de Voyage: devuelve [(índice_original, puntuación)] ordenado de más a menos relevante."""
    r = vo.rerank(consulta, documentos, model=modelo, top_k=top_k)
    return [(x.index, x.relevance_score) for x in r.results], r.total_tokens


# --------------------------------------------------------------------------- índices de Atlas
def asegurar_indice(col, base: str, definicion: dict, tipo: str = "search") -> str:
    """Crea (si no existe) un índice de Atlas Search ('search') o Vector Search ('vectorSearch').

    El nombre lleva una huella de la definición: si la definición cambia se crea un índice nuevo
    y se borra el anterior, así nunca se consulta un índice a medio reconstruir.
    """
    from pymongo.operations import SearchIndexModel

    huella = hashlib.sha1(json.dumps(definicion, sort_keys=True).encode()).hexdigest()[:6]
    nombre = f"{base}_{huella}"
    patron = re.compile(rf"^{re.escape(base)}_[0-9a-f]{{6}}$")
    existentes = [i["name"] for i in col.list_search_indexes()]
    for viejo in existentes:
        if patron.match(viejo) and viejo != nombre:
            col.drop_search_index(viejo)
    if nombre not in existentes:
        col.create_search_index(SearchIndexModel(definition=definicion, name=nombre, type=tipo))
    return nombre


def sincronizar(col, docs: list[dict]) -> None:
    """Inserta o reemplaza los documentos por _id y borra los que sobran, sin vaciar nunca la colección.

    Los índices de búsqueda se actualizan de forma asíncrona: si se vaciara y recargara la colección, una
    consulta lanzada justo después vería el índice a medias. Reemplazando documento a documento, cada
    consulta ve la versión anterior o la nueva, nunca un hueco. Los documentos sin _id reciben uno estable,
    derivado de su contenido.
    """
    from pymongo import ReplaceOne

    for d in docs:
        d.setdefault("_id", hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12])
    if docs:
        col.bulk_write([ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in docs])
    col.delete_many({"_id": {"$nin": [d["_id"] for d in docs]}})


def indice_existente(col, base: str) -> str:
    """Nombre del índice creado por asegurar_indice (p. ej. por 01_comparativa_modelos.py) para reutilizarlo."""
    patron = re.compile(rf"^{re.escape(base)}_[0-9a-f]{{6}}$")
    for info in col.list_search_indexes():
        if patron.match(info["name"]) and info.get("queryable"):
            return info["name"]
    raise SystemExit(f"No encuentro el índice '{base}_*' en la colección '{col.name}'. "
                     "Ejecuta antes:  python 01_comparativa_modelos.py")


def etapa_rankfusion(indice_vec: str, indice_txt: str, vector, texto: str, path_vec: str, campo_txt: str,
                     limite: int = 30, pesos: tuple[float, float] = (1, 1)) -> dict:
    """$rankFusion: fusión por rangos (RRF) de $vectorSearch y $search en una sola etapa de agregación."""
    return {"$rankFusion": {
        "input": {"pipelines": {
            "semantica": [{"$vectorSearch": {"index": indice_vec, "path": path_vec, "queryVector": vector,
                                             "numCandidates": max(150, limite * 15), "limit": limite}}],
            "lexica": [{"$search": {"index": indice_txt, "text": {"query": texto, "path": campo_txt}}},
                       {"$limit": limite}],
        }},
        "combination": {"weights": {"semantica": pesos[0], "lexica": pesos[1]}},
    }}


def esperar_indices(col, nombres: list[str], timeout: int = 900) -> None:
    t0 = time.time()
    pendientes = set(nombres)
    while True:
        estado = {i["name"]: i for i in col.list_search_indexes()}
        for nombre in list(pendientes):
            info = estado.get(nombre)
            if info and info.get("status") == "FAILED":
                raise RuntimeError(f"El índice {nombre} ha fallado: {info.get('message', info)}")
            if info and info.get("queryable") and info.get("status") == "READY":
                pendientes.discard(nombre)
        if not pendientes:
            return
        if time.time() - t0 > timeout:
            raise TimeoutError(f"Los índices {sorted(pendientes)} no están listos tras {timeout} s")
        print(f"   ... esperando a que estén listos {sorted(pendientes)} ({int(time.time() - t0)} s)", flush=True)
        time.sleep(5)


# --------------------------------------------------------------------------- evaluación y salida
def evaluar(rankings: dict[str, list[str]], consultas: list[dict], k: int = 5) -> dict[str, float]:
    """Acierto@1, acierto@k (algún relevante entre los k primeros) y MRR@10, en porcentaje."""
    n = len(consultas) or 1
    h1 = hk = mrr = 0.0
    for q in consultas:
        relevantes = set(q["relevantes"])
        lista = rankings.get(q["id"], [])[:10]
        pos = next((i for i, d in enumerate(lista) if d in relevantes), None)
        if pos is not None:
            mrr += 1 / (pos + 1)
            h1 += pos == 0
            hk += pos < k
    return {"acierto@1": 100 * h1 / n, f"acierto@{k}": 100 * hk / n, "mrr@10": 100 * mrr / n}


def metricas(rankings: dict[str, list[str]], consultas: list[dict], k: int = 5) -> list[str]:
    """[acierto@1, acierto@k, MRR@10] ya formateadas, para una fila de tabla."""
    r = evaluar(rankings, consultas, k)
    return [pct(r["acierto@1"]), pct(r[f"acierto@{k}"]), pct(r["mrr@10"])]


def pct(valor: float) -> str:
    return f"{valor:.1f}".replace(".", ",") + " %"


def imprimir_tabla(cabeceras: list[str], filas: list[list], columnas_texto: int = 1) -> None:
    """Tabla alineada para consola (las primeras `columnas_texto` columnas a la izquierda)."""
    anchos = [max(len(str(x)) for x in col) for col in zip(cabeceras, *filas)]

    def linea(celdas):
        return "  ".join(str(c).ljust(a) if i < columnas_texto else str(c).rjust(a)
                         for i, (c, a) in enumerate(zip(celdas, anchos)))

    print(linea(cabeceras))
    print("  ".join("-" * a for a in anchos))
    for fila in filas:
        print(linea(fila))


def titulo(texto: str) -> None:
    print("\n" + "=" * 100 + f"\n{texto}\n" + "=" * 100, flush=True)
