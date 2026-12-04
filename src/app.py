from pathlib import Path
import time

import pandas as pd
from transformers import pipeline

MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
MODEL_REVISION = "8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d"
INPUT = Path("data/raw/reviews.csv")
OUTPUT = Path("data/processed/reviews_with_sentiment.csv")


def sentiment_from_stars(stars):
    if stars <= 2:
        return "negative"
    if stars == 3:
        return "neutral"
    return "positive"


def main():
    start = time.time()

    df = pd.read_csv(INPUT)
    print(f"Reseñas cargadas: {len(df)}", flush=True)

    print("Cargando modelo...", flush=True)
    classifier = pipeline(
        "text-classification",
        model=MODEL,
        revision=MODEL_REVISION,
        device=-1,
    )

    texts = df["review_text"].fillna("").astype(str).tolist()
    predictions = []

    batch_size = 8

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        results = classifier(batch, truncation=True, max_length=512)
        predictions.extend(results)

        print(
            f"Procesadas: {min(i + batch_size, len(texts))}/{len(texts)}",
            flush=True,
        )

    df["predicted_stars"] = [
        int(result["label"].split()[0])
        for result in predictions
    ]

    df["confidence"] = [
        result["score"]
        for result in predictions
    ]

    df["predicted_sentiment"] = df["predicted_stars"].apply(
        sentiment_from_stars
    )

    df["rating_sentiment"] = df["rating"].apply(
        sentiment_from_stars
    )

    df["sentiment_matches_rating"] = (
        df["predicted_sentiment"] == df["rating_sentiment"]
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print("\nRESULTADOS", flush=True)
    print(df["predicted_sentiment"].value_counts(), flush=True)
    print(
        "\nCoincidencia sentimiento/estrellas:",
        f"{df['sentiment_matches_rating'].mean():.1%}",
        flush=True,
    )
    print(f"\nCSV generado: {OUTPUT}", flush=True)
    print(f"Tiempo total: {time.time() - start:.1f} segundos", flush=True)


if __name__ == "__main__":
    main()
