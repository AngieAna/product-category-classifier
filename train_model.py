"""
train_model.py
==============
Skript za treniranje i čuvanje modela koji predviđa kategoriju proizvoda
na osnovu njegovog naziva.

Koraci:
    1. Učitavanje podataka (data/products.csv)
    2. Čišćenje podataka (isti koraci kao u svesci notebooks/product_classification.ipynb)
    3. Provera modela na testnom skupu (80% učenje / 20% test, stratifikovano)
    4. Treniranje finalnog modela na SVIM podacima
    5. Čuvanje modela u models/product_category_model.pkl

Pokretanje (iz glavnog foldera projekta):
    python train_model.py
"""

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

# 📁 Putanje se računaju u odnosu na lokaciju ovog skripta,
#    pa skript radi bez obzira iz kog foldera se pokreće
GLAVNI_FOLDER = Path(__file__).resolve().parent
PUTANJA_PODATAKA = GLAVNI_FOLDER / "data" / "products.csv"
PUTANJA_MODELA = GLAVNI_FOLDER / "models" / "product_category_model.pkl"

# 🏷️ Pogrešno zapisane kategorije i njihovi ispravni nazivi
ISPRAVKE_KATEGORIJA = {
    "fridge": "Fridges",
    "CPU": "CPUs",
    "Mobile Phone": "Mobile Phones",
}


def pripremi_naziv(naziv):
    """Priprema naziv proizvoda: mala slova, jedan razmak između reči, bez razmaka na krajevima.

    Ista funkcija se koristi i u predict_category.py, da bi model uvek
    dobijao tekst u istom obliku.
    """
    naziv = str(naziv).lower()
    naziv = re.sub(r"\s+", " ", naziv)
    return naziv.strip()


def ucitaj_podatke(putanja):
    """Učitava CSV fajl sa proizvodima i vraća DataFrame."""
    df = pd.read_csv(putanja)
    print(f"📂 Učitano {len(df)} proizvoda iz {putanja.name}")
    return df


def ocisti_podatke(df):
    """Čisti podatke i vraća DataFrame sa kolonama product_title i category_label."""
    df = df.copy()

    # 1️⃣ Ujednačavanje naziva kolona (npr. "Product Title" -> "product_title")
    df.columns = (
        df.columns.str.strip().str.lower().str.strip("_").str.replace(" ", "_")
    )

    # 2️⃣ Uklanjanje redova bez naziva ili kategorije
    #    (tekst koji sadrži samo razmake takođe smatramo praznim)
    for kolona in ["product_title", "category_label"]:
        df[kolona] = df[kolona].str.strip().replace("", np.nan)
    df = df.dropna(subset=["product_title", "category_label"])

    # 3️⃣ Ispravka pogrešno zapisanih kategorija
    df["category_label"] = df["category_label"].replace(ISPRAVKE_KATEGORIJA)

    # 4️⃣ Standardizacija naziva proizvoda (mala slova, sređeni razmaci)
    df["product_title"] = df["product_title"].apply(pripremi_naziv)

    # 5️⃣ Uklanjanje duplikata (isti naziv i ista kategorija)
    df = df.drop_duplicates(subset=["product_title", "category_label"])

    # 6️⃣ Uklanjanje kontradiktornih redova (isti naziv, različite kategorije)
    df = df[~df.duplicated(subset=["product_title"], keep=False)]

    df = df[["product_title", "category_label"]].reset_index(drop=True)
    print(f"🧹 Posle čišćenja: {len(df)} proizvoda, "
          f"{df['category_label'].nunique()} kategorija")
    return df


def napravi_model():
    """Pravi pipeline finalnog modela: TF-IDF (cele reči + delovi reči) -> Linear SVM."""
    return Pipeline([
        ("tfidf", FeatureUnion([
            # 🔤 cele reči
            ("reci", TfidfVectorizer(ngram_range=(1, 1))),
            # 🔡 delovi reči od 2 do 5 slova (pomažu kod šifri modela, npr. "kgv39vl31g")
            ("delovi", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))),
        ])),
        ("model", LinearSVC()),
    ])


def proveri_model(X, y):
    """Trenira model na 80% podataka i ocenjuje ga na preostalih 20%."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = napravi_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n📊 Provera modela na testnom skupu:")
    print(f"   🎯 Tačnost: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"   ⚖️ F1 macro: {f1_score(y_test, y_pred, average='macro') * 100:.2f}%")
    print("\n📋 Klasifikacioni izveštaj:")
    print(classification_report(y_test, y_pred, digits=3))


def sacuvaj_model(model, putanja):
    """Čuva istrenirani model u .pkl fajl."""
    putanja.parent.mkdir(parents=True, exist_ok=True)   # pravi folder models ako ne postoji
    with open(putanja, "wb") as f:
        pickle.dump(model, f)
    print(f"💾 Model sačuvan: {putanja}")


def main():
    print("🚀 Pokrećem treniranje modela...\n")

    # 📂 Učitavanje i 🧹 čišćenje
    df = ucitaj_podatke(PUTANJA_PODATAKA)
    df = ocisti_podatke(df)
    X, y = df["product_title"], df["category_label"]

    # 📊 Provera modela na testnom skupu
    proveri_model(X, y)

    # 📚 Treniranje finalnog modela na SVIM podacima
    print("📚 Treniram finalni model na svim podacima...")
    finalni_model = napravi_model()
    finalni_model.fit(X, y)

    # 💾 Čuvanje
    sacuvaj_model(finalni_model, PUTANJA_MODELA)
    print("\n✅ Gotovo!")


if __name__ == "__main__":
    main()