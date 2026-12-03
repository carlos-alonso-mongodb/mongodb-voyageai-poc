# MongoDB Atlas + Voyage AI · POC de búsqueda en un archivo audiovisual

Scripts en Python para **reproducir y mejorar la comparativa de modelos de embeddings** (voyage-4-nano frente
a los modelos de Voyage AI que sirve Atlas) y para probar, sobre vuestro propio clúster, las capacidades de
**MongoDB Atlas + Voyage AI** que más aportan a un archivo audiovisual: búsqueda híbrida, reordenado nativo,
embeddings contextualizados, Automated Embedding, tesauro, grafo de conocimiento, búsqueda en imágenes y
vídeo, cuantización, ejecución en local, búsqueda anidada por programas, consultas de documentalista y
explicabilidad del ranking.

> **El dataset es sintético**: 16 programas y 108 segmentos con código de tiempo, minutado de IA y minutado
> manual, inventados a partir de acontecimientos públicos. Sirve para que todo funcione desde el primer
> minuto. Después se sustituye por vuestros datos (ver [Usar vuestros datos](#usar-vuestros-datos)).

## Puesta en marcha

Necesitáis Python 3.10 o superior (probado con 3.12) y acceso al clúster de Atlas.

```bash
git clone https://github.com/carlos-alonso-mongodb/mongodb-voyageai-poc.git
cd mongodb-voyageai-poc
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                       # y completadlo con vuestros datos
python 00_hola_mundo.py
```

### El fichero `.env`: lo completáis vosotros

`.env.example` es la plantilla. **Copiadlo como `.env` y rellenadlo con vuestros datos.** `.env` está en
`.gitignore` y no se sube nunca al repositorio.

| Variable | Qué poner |
|---|---|
| `MONGO_URI` | Cadena de conexión del clúster (Atlas → *Connect* → *Drivers*) |
| `VOYAGE_API` | Clave de la API de modelos. Las que se crean en Atlas empiezan por `al-` |
| `ENDPOINT` | Endpoint de la API de modelos. **Obligatorio si la clave tiene ámbito geográfico**: `eu.ai.mongodb.com` para claves con ámbito Europa |
| `MONGO_DB` | Opcional. Base de datos de la POC; por defecto `poc_voyageai` |

> Si Voyage responde *403* mencionando el ámbito geográfico, revisad `ENDPOINT`: el SDK no redirige
> por sí solo las claves con ámbito.

## Los scripts

Empezad por el `00` y el `01`. El resto se ejecuta en cualquier orden (`04`, `05` y `06` reutilizan la colección
que carga el `01`; los demás crean la suya). Cada script explica en su cabecera qué hace y qué opciones admite: `python <script> --help`.

| Script | Qué enseña | Capacidad |
|---|---|---|
| `00_hola_mundo.py` | Lo mínimo en ~80 líneas y sin código auxiliar: vectorizar, guardar, indexar, buscar y reordenar | `embed` · `$vectorSearch` · `rerank` |
| `01_comparativa_modelos.py` | Reproduce la tabla del informe (solo significado, híbrida IA, híbrida manual) con voyage-4-large, voyage-4 y voyage-4-lite, más reordenado. `--con-nano` añade voyage-4-nano en local | `$vectorSearch` · `$rankFusion` · Atlas Search · rerank |
| `02_contexto.py` | ¿Frase o tramo? Segmento suelto, tramo de 80 s, segmento + título y **voyage-context-4** | Embeddings contextualizados |
| `03_autoembedding.py` | Búsqueda semántica **sin código de vectorización**: MongoDB vectoriza al insertar y al consultar | Automated Embedding |
| `04_rerank.py` | rerank-3-lite, rerank-3 y rerank-2.5 (en Legacy desde septiembre de 2026); la etapa **`$rerank` nativa**; instrucciones al reranker | Reordenado por API y nativo |
| `05_tesauro_y_busqueda_lexica.py` | Atlas Search para documentalistas: tesauro, analizador a medida, erratas, resaltado, facetas, prefiltro léxico (*preview*) y `$scoreFusion` | Atlas Search |
| `06_grafo_graphlookup.py` | GraphRAG en la propia base de datos: jerarquía geográfica, taxonomía de sucesos y «ver también» | `$graphLookup` + `$vectorSearch` |
| `07_multimodal.py` | Buscar dentro de imágenes y vídeo, con texto o con otra imagen; fotograma y texto en **un solo vector** (entrada intercalada) | voyage-multimodal-3.5 |
| `08_cuantizacion.py` | Calidad frente a memoria: Matryoshka, int8, binario, BinData y calculadora de RAM | Cuantización |
| `09_nano_local.py` | voyage-4-nano en vuestras máquinas, consultando un archivo vectorizado con voyage-4-large | Espacio vectorial compartido |
| `10_programas_y_segmentos.py` | El programa como documento con sus segmentos dentro: búsqueda vectorial anidada que devuelve programas (filtros de programa y de segmento) y búsqueda léxica que devuelve segmentos | `nestedRoot` · `returnScope` |
| `11_consultas_documentalistas.py` | Consultas booleanas, por campo y de proximidad; tesauro jerárquico; nombres mal escritos (fonética); autocompletado; facetas de selección múltiple; orden por fecha y paginación | `queryString` · sinónimos explícitos · `doubleMetaphone` |
| `12_puntuacion_y_explicabilidad.py` | Reglas de negocio dentro de la fusión híbrida y por qué sale (o no) cada resultado | `$scoreFusion` con expresión · `scoreDetails` · `explain` |

`common.py` reúne lo repetitivo: lectura del `.env`, clientes, carga de datos, vectorización con caché en
disco (`.cache/`, para no pagar dos veces lo mismo), creación de índices y métricas.

## Resultados de referencia con el dataset de ejemplo

Ejecución sobre un clúster M10 con MongoDB 9.0. Métricas: **acierto@1** (el segmento correcto sale el
primero), **acierto@k** (sale entre los k primeros) y **MRR@10** (premia que salga cuanto más arriba
mejor). Con 108 segmentos casi todo acierta en el top 5, así que la métrica que discrimina es acierto@1.
**Con vuestro corpus las diferencias serán mayores**: repetid las pruebas con vuestros datos.

**01 · Comparativa de modelos** (acierto@1, 82 consultas):

| Modelo | Solo significado (IA) | Híbrida (IA) | Híbrida (manual) | Híbrida + rerank-3 (IA) | Híbrida + rerank-3 (manual) |
|---|---|---|---|---|---|
| voyage-4-large | **95,1 %** | 87,8 % | 92,7 % | 96,3 % | **97,6 %** |
| voyage-4 | 93,9 % | 89,0 % | 89,0 % | 96,3 % | 97,6 % |
| voyage-4-lite | 89,0 % | 87,8 % | 86,6 % | 96,3 % | 97,6 % |
| voyage-4-nano (local) | 86,6 % | 86,6 % | 86,6 % | 96,3 % | 97,6 % |
| documentos large + consultas nano | 93,9 % | 87,8 % | 90,2 % | 96,3 % | 97,6 % |

- El orden esperado se cumple: large > 4 > lite > nano, ya sin reordenar.
- Vectorizar el archivo con voyage-4-large y seguir consultando con nano sube de 86,6 % a 93,9 %
  (espacio vectorial compartido, ver `09`).
- La híbrida con pesos 1:1 empeora el acierto@1 cuando el modelo es bueno: dad más peso a la parte
  semántica (ver `05`).
- Con reordenado todos los modelos convergen porque, con un dataset tan pequeño, todos meten el segmento
  correcto entre los 30 candidatos. Con millones de segmentos, el modelo de embeddings decide qué
  llega a esos candidatos.

**Resto de scripts** (lo más destacado):

| Script | Resultado |
|---|---|
| `02` contexto | Acierto@1: segmento suelto 95,1 % · tramo de 80 s 93,9 % · voyage-context-4 98,8 %, con el código de tiempo exacto del segmento |
| `03` autoEmbed | Índice vectorizado por Atlas en 68 s; un segmento insertado sin vector aparece en las búsquedas en menos de 3 s; acierto@1 95,1 % (igual que vectorizando en la aplicación) |
| `04` rerank | Acierto@1 de la híbrida: 87,8 % → 95,1 % (rerank-3-lite) · 96,3 % (rerank-3) · 97,6 % (rerank-2.5), con menos de 200 ms por consulta. `$rerank` nativo funcionando en la misma agregación |
| `05` Atlas Search | Sobre el minutado manual, el tesauro y las erratas suben la búsqueda léxica de 50 % a 66,7 % (acierto@1 en consultas de tesauro, jerga y erratas); la híbrida 2:1 con tesauro iguala a la semántica (92,7 %) |
| `07` multimodal | Texto → imagen sin ningún texto asociado a las imágenes: acierto@1 83,3 %, acierto@3 100 %; consultas en español, inglés y catalán; vídeo MP4 vectorizado y recuperado entre los fotogramas |
| `08` cuantización | Con cuantización `binary` del índice (rescoring con los float32 en disco) se mantiene el 95,1 % de acierto@1 con 1/24 de la RAM: 380 M de vectores de 1024 dimensiones caben en ~65 GB en lugar de ~1,6 TB. BinData float32 ocupa 3,2 veces menos que un array |
| `07` intercalado | Fotograma + resumen del programa en un solo vector: acierto@1 91,7 %, frente a 83,3 % con la imagen sola y 50 % con el texto solo |
| `10` anidada | ¿Sale primero el programa correcto?: 100 % con la búsqueda anidada por segmentos (max), frente a 91,5 % con un vector por programa (título + resumen) |
| `11` documentalistas | `"barro rodillas"~3`, `(desbord* OR anegad* OR inund*) AND NOT titulo:Bilbao`; «catástrofe natural» encuentra 10 programas con el tesauro jerárquico y 1 sin él; «Payporta», «Gugenheim» o «Masagon» encuentran Paiporta, Guggenheim y Mazagón |
| `12` explicabilidad | Una regla con un campo del documento (dar ventaja a las declaraciones) cambia el primer resultado dentro de `$scoreFusion`; `explain` dice por qué no sale un segmento: `Filter`, `LimitCap` o `NonCompetitiveScore` |
| `09` nano local | Consultas con voyage-4-nano en local (~45 ms frente a 125-150 ms por API) sobre un archivo vectorizado con voyage-4-large: 93,9 % de acierto@1, frente al 86,6 % de nano con nano |

## Usar vuestros datos

Basta con sustituir los ficheros de `data/` y volver a ejecutar:

- `archivo_audiovisual.json`: `programas`, cada uno con `programa_id`, `titulo`, `serie`, `genero`, `canal`,
  `fecha_emision`, `evento`, `lugares`, `temas` y `segmentos` (`id`, `tc_in`, `tc_out`, `minutado_ia`,
  `minutado_manual`).
- `consultas.json`: `id`, `tipo` (para el desglose), `consulta` y `relevantes` (ids de segmentos correctos).
  Con 50-100 consultas reales de documentalistas ya se ven diferencias claras entre configuraciones.
- `tesauro.json` (equivalencias y jerarquía de términos genéricos y específicos), `grafo.json` y `fotogramas.json`:
  el tesauro de `05` y `11`, el grafo de lugares y sucesos de `06` y los fotogramas de `07`.

## Qué necesita cada capacidad

| Capacidad | Requisito |
|---|---|
| `$rankFusion` / `$scoreFusion` | MongoDB 8.0+ / 8.3+ (el clúster de la POC tiene 9.0). También en despliegues propios |
| Automated Embedding (`03`) | Atlas (GA desde agosto de 2026; la inferencia en la UE, en *preview*). En M10/M20 la documentación pide autoescalado de almacenamiento con tamaño máximo M30 o superior. Se factura en Atlas y no necesita clave de API. En despliegues propios está en *preview* |
| `$rerank` nativo (`04`) | Atlas, MongoDB 8.3+. GA desde septiembre de 2026; se activa en el ajuste *Native Reranking* del proyecto. Si no está disponible, el script usa el reordenado por API, que da el mismo resultado |
| Búsqueda anidada (`10`) | Solo Atlas (mongot autogestionado no admite `nestedRoot`). GA desde junio de 2026; cuantización `scalar` o ninguna (la `binary` aún no); cada programa, con sus segmentos y vectores, debe caber en los 16 MB de un documento. `returnScope` y `$meta: "searchRootDocumentId"`: MongoDB 8.3+ y `storedSource` en el campo `embeddedDocuments` |
| `$scoreFusion` con expresión (`12`) | MongoDB 8.3+. La expresión puede usar campos del documento (probado en 9.0.9) |
| Fonética (`11`) | Filtro `doubleMetaphone` (julio de 2026) |
| voyage-4-nano (`01 --con-nano`, `09`) | `pip install "voyageai[local]"` (instala PyTorch y descarga el modelo de Hugging Face la primera vez) |
| Vídeo (`07 --video clip.mp4`) | `ffmpeg` y `pip install "voyageai[video]"` para optimizar el vídeo; sin ellos se envía tal cual (hasta 20 MB) |
| Imágenes (`07`) | Salida a internet: se descargan de Wikimedia Commons al ejecutar |

## Datos, residencia y entrenamiento

- **Claves con ámbito Europa** (`eu.ai.mongodb.com`): el contenido se procesa dentro del Espacio Económico
  Europeo y lo que se guarda en registros se queda allí; si esa región no puede atender una petición, falla
  en lugar de irse a otra. Residencia en Europa GA desde septiembre de 2026, con un recargo del 10 % sobre los
  tokens. La organización puede exigir que todas las claves nuevas se creen con ámbito Europa.
- **`$rerank` nativo** todavía no admite fijar la región. Si el contenido debe procesarse en la UE, usad el
  reordenado por API con la clave europea (como hace `01`). **Automated Embedding** tiene la inferencia en la
  UE en *preview*.
- **Entrenamiento**: lo que se envía directamente a la API de modelos con una cuenta de autoservicio puede
  usarse para mejorar los modelos de Voyage salvo que la organización lo desactive (*Organization Settings* →
  *Help Improve Voyage AI Models*; para cambiarlo hace falta un método de pago registrado). Lo que pasa por
  Automated Embedding o `$rerank`, o por un contrato con MongoDB, no se usa nunca para entrenar.

## Otras capacidades, sin script en este repositorio

- **Servidor MCP de MongoDB** (`mongodb-mcp-server`, y servidor MCP gestionado en Atlas): asistentes de IA
  (Claude, Copilot, Cursor...) consultan el archivo en modo solo lectura, con `$vectorSearch` sobre índices
  `autoEmbed`, fusión híbrida y `$rerank` desde su herramienta `aggregate`.
- **Atlas Stream Processing** con `$vectorSearch` (GA en agosto de 2026): enriquecer o deduplicar material
  nuevo según llega.
- **Modelos de Voyage en vuestra cuenta de nube**: paquetes de modelo de MongoDB en AWS Marketplace/SageMaker
  (voyage-4-large, voyage-4, voyage-4-lite, voyage-multimodal-3.5), además de voyage-4-nano en abierto.
- **MongoDB Search y Vector Search autogestionados** (Community y Enterprise Advanced): en Enterprise Advanced
  el proceso de búsqueda (`mongot`) se despliega con el operador de Kubernetes.

## Coste y limpieza

- Ejecutar todos los scripts cuesta céntimos: unas decenas de miles de tokens de embeddings y unos pocos
  millones de tokens de reordenado. Los vectores se guardan en `.cache/`; borradla para recalcular.
- Todo se crea en la base de datos `poc_voyageai` (o la de `MONGO_DB`). Para dejar el clúster como estaba:
  `db.dropDatabase()` desde `mongosh`, o borrad las colecciones que no queráis.

## Licencias de las imágenes

Las imágenes de `07_multimodal.py` son fotografías de Wikimedia Commons con licencias Creative Commons.
No se incluyen en el repositorio: se descargan al ejecutar. Autor, licencia y página de cada una están en
`data/fotogramas.json` y se guardan junto a cada vector.
