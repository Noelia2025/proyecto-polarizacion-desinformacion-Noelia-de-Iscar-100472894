import os
import json
import pandas as pd


def convert_annotations(annotation):
    """
    Convierte las anotaciones originales del dataset PHEME en etiquetas
    más interpretables: true, false o unverified.

    La lógica se basa en los campos:
    - misinformation
    - true

    Casos:
    misinformation = 0, true = 0  -> unverified
    misinformation = 0, true = 1  -> true
    misinformation = 1, true = 0  -> false
    misinformation = 1, true = 1  -> caso inconsistente
    """

    if annotation is None:
        return None

    if "misinformation" in annotation.keys() and "true" in annotation.keys():
        misinfo = int(annotation["misinformation"])
        true = int(annotation["true"])

        if misinfo == 0 and true == 0:
            return "unverified"
        elif misinfo == 0 and true == 1:
            return "true"
        elif misinfo == 1 and true == 0:
            return "false"
        elif misinfo == 1 and true == 1:
            return None

    elif "misinformation" in annotation.keys() and "true" not in annotation.keys():
        misinfo = int(annotation["misinformation"])

        if misinfo == 0:
            return "unverified"
        elif misinfo == 1:
            return "false"

    elif "true" in annotation.keys() and "misinformation" not in annotation.keys():
        return None

    return None


def load_json_safe(path):
    """
    Carga un archivo JSON de forma segura.
    Si algún archivo está corrupto, vacío o no se puede leer,
    devuelve None en lugar de romper todo el programa.
    """

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def is_hidden_or_system_file(name):
    """
    Devuelve True si el archivo/carpeta es oculto o auxiliar del sistema.
    Esto sirve para ignorar archivos generados por macOS como:
    - .DS_Store
    - ._archivo.json
    """

    return name.startswith(".") or name.startswith("._")


def extract_tweet_info(tweet_json):
    """
    Extrae variables relevantes de un tweet en formato JSON.
    """

    if tweet_json is None:
        return None

    entities = tweet_json.get("entities", {})
    user = tweet_json.get("user", {})

    if not isinstance(entities, dict):
        entities = {}

    if not isinstance(user, dict):
        user = {}

    hashtags = entities.get("hashtags", [])
    urls = entities.get("urls", [])

    if not isinstance(hashtags, list):
        hashtags = []

    if not isinstance(urls, list):
        urls = []

    return {
        "tweet_id": tweet_json.get("id_str", tweet_json.get("id")),
        "text": tweet_json.get("text"),
        "created_at": tweet_json.get("created_at"),
        "lang": tweet_json.get("lang"),
        "retweet_count": tweet_json.get("retweet_count"),
        "favorite_count": tweet_json.get("favorite_count"),
        "num_hashtags": len(hashtags),
        "num_urls": len(urls),
        "user_followers_count": user.get("followers_count"),
        "user_friends_count": user.get("friends_count"),
        "user_statuses_count": user.get("statuses_count"),
        "user_verified": user.get("verified"),
    }


def count_reactions(thread_path):
    """
    Cuenta cuántas respuestas tiene cada hilo.
    Ignora archivos ocultos o auxiliares del sistema.
    """

    reactions_path = os.path.join(thread_path, "reactions")

    if not os.path.exists(reactions_path):
        return 0

    reaction_files = [
        file_name
        for file_name in os.listdir(reactions_path)
        if file_name.endswith(".json") and not is_hidden_or_system_file(file_name)
    ]

    return len(reaction_files)


def load_pheme_source_tweets(base_path):
    """
    Carga únicamente los tweets fuente del dataset PHEME.

    Recorre:
    - eventos
    - carpetas rumours / non-rumours
    - hilos de conversación
    - annotation.json
    - source-tweets

    Devuelve un DataFrame con una fila por tweet fuente real.
    """

    rows = []

    for event_folder in os.listdir(base_path):

        if is_hidden_or_system_file(event_folder):
            continue

        event_path = os.path.join(base_path, event_folder)

        if not os.path.isdir(event_path):
            continue

        event_name = event_folder.replace("-all-rnr-threads", "")

        for label_folder in ["rumours", "non-rumours"]:

            label_path = os.path.join(event_path, label_folder)

            if not os.path.exists(label_path):
                continue

            rumour_label = "rumour" if label_folder == "rumours" else "non-rumour"

            for thread_id in os.listdir(label_path):

                if is_hidden_or_system_file(thread_id):
                    continue

                thread_path = os.path.join(label_path, thread_id)

                if not os.path.isdir(thread_path):
                    continue

                annotation_path = os.path.join(thread_path, "annotation.json")
                annotation = load_json_safe(annotation_path)

                veracity_label = convert_annotations(annotation)

                category = None
                is_turnaround = None

                if annotation is not None:
                    category = annotation.get("category")
                    is_turnaround = annotation.get("is_turnaround")

                source_tweets_path = os.path.join(thread_path, "source-tweets")

                if not os.path.exists(source_tweets_path):
                    source_tweets_path = os.path.join(thread_path, "source-tweet")

                if not os.path.exists(source_tweets_path):
                    continue

                for file_name in os.listdir(source_tweets_path):

                    if is_hidden_or_system_file(file_name):
                        continue

                    if not file_name.endswith(".json"):
                        continue

                    tweet_path = os.path.join(source_tweets_path, file_name)
                    tweet_json = load_json_safe(tweet_path)

                    tweet_info = extract_tweet_info(tweet_json)

                    if tweet_info is None:
                        continue

                    if tweet_info.get("text") is None:
                        continue

                    row = {
                        "event": event_name,
                        "thread_id": thread_id,
                        "rumour_label": rumour_label,
                        "veracity_label": veracity_label,
                        "category": category,
                        "is_turnaround": is_turnaround,
                        "num_reactions": count_reactions(thread_path),
                    }

                    row.update(tweet_info)
                    rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":

    base_path = "data/raw/PHEME_veracity/all-rnr-annotated-threads"

    df = load_pheme_source_tweets(base_path)

    print("Dataset cargado correctamente")
    print("Filas:", df.shape[0])
    print("Columnas:", df.shape[1])
    print(df.head())

    output_path = "data/processed/pheme_source_tweets.csv"
    df.to_csv(output_path, index=False)

    print("CSV guardado en:", output_path)