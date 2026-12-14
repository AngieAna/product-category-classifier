"""
predict_category.py
===================
Interaktivni skript za testiranje modela: korisnik unese naziv proizvoda,
a model predloži kategoriju.

Pre prvog korišćenja model mora da postoji u models/product_category_model.pkl
(pravi ga skript train_model.py).

Pokretanje (iz glavnog foldera projekta):
    python predict_category.py                          -> interaktivni režim
    python predict_category.py "iphone 7 32gb gold"     -> jedno predviđanje
"""

import pickle
import sys

import numpy as np

# ♻️ Koristimo ISTU funkciju za pripremu naziva i istu putanju kao pri treniranju
from train_model import PUTANJA_MODELA, pripremi_naziv

# 🛑 Reči kojima korisnik izlazi iz programa
KOMANDE_ZA_IZLAZ = {"izlaz", "exit", "quit", "q"}


def ucitaj_model(putanja):
    """Učitava istrenirani model iz .pkl fajla."""
    if not putanja.exists():
        print(f"❌ Model nije pronađen: {putanja}")
        print("   Prvo pokreni: python train_model.py")
        sys.exit(1)

    with open(putanja, "rb") as f:
        return pickle.load(f)


def predvidi_kategoriju(model, naziv, broj_predloga=3):
    """Vraća listu najverovatnijih kategorija za dati naziv, od najbolje ka slabijoj.

    Linear SVM za svaku kategoriju daje "ocenu" (decision_function).
    Što je ocena veća, model je sigurniji da proizvod pripada toj kategoriji.
    """
    pripremljen_naziv = pripremi_naziv(naziv)
    ocene = model.decision_function([pripremljen_naziv])[0]
    najbolje = np.argsort(ocene)[::-1][:broj_predloga]
    return [model.classes_[i] for i in najbolje]


def prikazi_predvidjanje(model, naziv):
    """Ispisuje glavni predlog i dodatne moguće kategorije."""
    predlozi = predvidi_kategoriju(model, naziv)
    print(f"   🏷️  Predložena kategorija: {predlozi[0]}")
    print(f"   💭 Ostale mogućnosti:     {', '.join(predlozi[1:])}\n")


def interaktivni_rezim(model):
    """Petlja u kojoj korisnik unosi nazive proizvoda jedan po jedan."""
    print("=" * 60)
    print("🛍️  PREDIKCIJA KATEGORIJE PROIZVODA")
    print("=" * 60)
    print("Unesi naziv proizvoda i pritisni Enter.")
    print("Za izlaz ukucaj: izlaz\n")

    while True:
        naziv = input("📝 Naziv proizvoda: ").strip()

        # 🛑 Izlaz iz programa
        if naziv.lower() in KOMANDE_ZA_IZLAZ:
            print("👋 Doviđenja!")
            break

        # ⚠️ Prazan unos
        if not naziv:
            print("   ⚠️ Naziv ne može biti prazan. Pokušaj ponovo.\n")
            continue

        prikazi_predvidjanje(model, naziv)


def main():
    model = ucitaj_model(PUTANJA_MODELA)

    # 📌 Ako je naziv prosleđen u komandi, radimo jedno predviđanje
    if len(sys.argv) > 1:
        naziv = " ".join(sys.argv[1:])
        print(f"📝 Naziv proizvoda: {naziv}")
        prikazi_predvidjanje(model, naziv)
    else:
        interaktivni_rezim(model)


if __name__ == "__main__":
    main()