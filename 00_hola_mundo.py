"""
00_hola_mundo.py — Lo mínimo para empezar con Voyage AI + MongoDB Atlas.

  1. Conecta con MongoDB y con Voyage AI (datos del .env)
  2. Convierte unos textos en vectores con voyage-4-large
  3. Los guarda en MongoDB (texto y vector en el mismo documento)
  4. Crea el índice vectorial
  5. Busca por significado con $vectorSearch
  6. Reordena los resultados con rerank-3

Antes:  pip install -r requirements.txt   y   cp .env.example .env  (completarlo)
Uso:    python 00_hola_mundo.py
"""
import os
import time

import voyageai
from dotenv import find_dotenv, load_dotenv
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

load_dotenv(find_dotenv(usecwd=True))

# 1. Conexiones ---------------------------------------------------------------------------------
mongo = MongoClient(os.environ["MONGO_URI"])
coleccion = mongo[os.getenv("MONGO_DB", "poc_voyageai")]["hola_mundo"]

endpoint = os.getenv("ENDPOINT", "")  # p. ej. eu.ai.mongodb.com para claves de Atlas con ámbito Europa
base_url = None
if endpoint:
    base_url = endpoint if endpoint.startswith("http") else f"https://{endpoint}/v1"
vo = voyageai.Client(api_key=os.environ["VOYAGE_API"], base_url=base_url)
print("Conectado a MongoDB", mongo.server_info()["version"])

# 2. Textos -> vectores ---------------------------------------------------------------------------
textos = [
    "Plano general de la Puerta del Sol cubierta de nieve al amanecer; un quitanieves abre paso.",
    "Jóvenes se deslizan con esquís por la Gran Vía nevada durante la borrasca.",
    "Una colada de lava avanza por una zona residencial y derriba una vivienda.",
    "Voluntarios con monos blancos retiran chapapote de la playa con palas y cubos.",
    "Policías dirigen el tráfico a mano en cruces con los semáforos apagados.",
    "Aficionados celebran el título de la selección en una plaza abarrotada.",
]
vectores = vo.embed(textos, model="voyage-4-large", input_type="document").embeddings
print(f"{len(vectores)} vectores de {len(vectores[0])} dimensiones")

# 3. Guardar en MongoDB (la primera vez; para recargar los textos: coleccion.drop()) ----------------
if coleccion.count_documents({}) == 0:
    coleccion.insert_many([{"texto": t, "embedding": v} for t, v in zip(textos, vectores)])

# 4. Índice vectorial (se crea una sola vez) ------------------------------------------------------
if not list(coleccion.list_search_indexes("vector_index")):
    coleccion.create_search_index(SearchIndexModel(
        name="vector_index",
        type="vectorSearch",
        definition={"fields": [
            {"type": "vector", "path": "embedding", "numDimensions": 1024, "similarity": "cosine"},
        ]},
    ))
while not any(i.get("queryable") for i in coleccion.list_search_indexes("vector_index")):
    print("Esperando a que el índice esté listo...")
    time.sleep(5)

# 5. Búsqueda por significado ---------------------------------------------------------------------
pregunta = "temporal de nieve en Madrid"
vector_pregunta = vo.embed([pregunta], model="voyage-4-large", input_type="query").embeddings[0]
resultados = list(coleccion.aggregate([
    {"$vectorSearch": {
        "index": "vector_index",
        "path": "embedding",
        "queryVector": vector_pregunta,
        "numCandidates": 50,
        "limit": 3,
    }},
    {"$project": {"_id": 0, "texto": 1, "score": {"$meta": "vectorSearchScore"}}},
]))
print(f"\nBúsqueda: «{pregunta}»")
for r in resultados:
    print(f"  {r['score']:.3f}  {r['texto']}")

# 6. Reordenar con rerank-3 -----------------------------------------------------------------------
reordenado = vo.rerank(pregunta, [r["texto"] for r in resultados], model="rerank-3")
print("\nReordenado con rerank-3:")
for r in reordenado.results:
    print(f"  {r.relevance_score:.3f}  {r.document}")
