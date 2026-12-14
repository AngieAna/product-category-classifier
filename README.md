# 🛍️ Predikcija kategorije proizvoda na osnovu naslova

Model mašinskog učenja koji na osnovu **naziva proizvoda** automatski predlaže njegovu **kategoriju** (npr. `iphone 7 32gb gold` → `Mobile Phones`).

Projekat je napravljen za online prodavnicu koja svakodnevno unosi hiljade novih proizvoda: umesto ručne kategorizacije, model odmah predlaže tačnu kategoriju, što ubrzava rad tima i smanjuje broj grešaka.

---

## 🏆 Rezultati

| Metrika | Vrednost |
|---|---|
| 🎯 Tačnost (accuracy) | **98,90%** |
| ⚖️ F1 macro | **98,92%** |
| 🧪 Test proizvodi iz zadatka | **6 / 6 tačno** |

**Finalni model:** Linear SVM + TF-IDF (cele reči + delovi reči od 2 do 5 slova)

---

## 📁 Struktura projekta

```
product-category-classifier/
├── data/
│   └── products.csv                     # skup podataka (35.311 proizvoda)
├── models/
│   └── product_category_model.pkl       # istrenirani model
├── notebooks/
│   └── product_classification.ipynb     # kompletna analiza, čišćenje, karakteristike, modeli i evaluacija
├── train_model.py                       # skript za treniranje i čuvanje modela
├── predict_category.py                  # skript za interaktivno testiranje modela
├── requirements.txt                     # potrebne biblioteke
└── README.md
```

---

## ⚙️ Instalacija

Potreban je **Python 3.12 ili noviji** (projekat je razvijen na Python 3.14).

```bash
# 1. Kloniraj repozitorijum
git clone https://github.com/AngieAna/product-category-classifier.git
cd product-category-classifier

# 2. Instaliraj potrebne biblioteke
pip install -r requirements.txt
```

---

## 🚀 Korišćenje

Sve komande se pokreću iz **glavnog foldera projekta**.

### 1️⃣ Treniranje modela

```bash
python train_model.py
```

Skript učitava i čisti podatke, proverava model na testnom skupu (ispisuje tačnost i klasifikacioni izveštaj), trenira finalni model na svim podacima i čuva ga u `models/product_category_model.pkl`.

> 💡 Model je već istreniran i sačuvan u repozitorijumu, pa ovaj korak nije obavezan. Potreban je samo ako se podaci promene.

### 2️⃣ Testiranje modela – interaktivni režim

```bash
python predict_category.py
```

Unesi naziv proizvoda i pritisni Enter. Za izlaz ukucaj `izlaz`.

```
📝 Naziv proizvoda: bosch serie 4 kgv39vl31g
   🏷️  Predložena kategorija: Fridge Freezers
   💭 Ostale mogućnosti:     Dishwashers, Washing Machines
```

### 3️⃣ Testiranje modela – jedno predviđanje

```bash
python predict_category.py "samsung galaxy a52 128gb"
```

---

## 🧪 Test primeri

| Naziv proizvoda | Očekivana kategorija | Predviđanje |
|---|---|---|
| iphone 7 32gb gold,4,3,Apple iPhone 7 32GB | Mobile Phones | ✅ |
| olympus e m10 mark iii geh use silber | Digital Cameras | ✅ |
| kenwood k20mss15 solo | Microwaves | ✅ |
| bosch wap28390gb 8kg 1400 spin | Washing Machines | ✅ |
| bosch serie 4 kgv39vl31g | Fridge Freezers | ✅ |
| smeg sbs8004po | Fridge Freezers | ✅ |

---

## 🔬 Kako je model napravljen

Ceo postupak, sa objašnjenjem svake odluke, nalazi se u svesci [`notebooks/product_classification.ipynb`](notebooks/product_classification.ipynb). Ukratko:

### 🧹 Čišćenje podataka (35.311 → 30.822 proizvoda)
- ujednačeni nazivi kolona (npr. `Product Title` → `product_title`);
- uklonjeno 215 redova bez naziva ili kategorije;
- ispravljene pogrešno zapisane kategorije (`fridge` → `Fridges`, `CPU` → `CPUs`, `Mobile Phone` → `Mobile Phones`), pa je broj kategorija sveden sa 13 na **10**;
- uklonjeno 4.270 duplikata i 4 kontradiktorna reda (isti naziv, različite kategorije).

### ⚙️ Inženjering karakteristika
| Ideja | Rezultat | Odluka |
|---|---|---|
| Dodatne karakteristike (broj karaktera, reči, cifara, specijalni znakovi, najduža reč) | +0,03% (zanemarljivo) | ❌ ne koristimo |
| Reči velikim slovima (USB, LED…) | svi nazivi su malim slovima | ❌ nema smisla |
| Parovi reči (bigrami) | −0,16% | ❌ ne koristimo |
| **Delovi reči od 2 do 5 slova** | **+2,29%** | ✅ **koristimo** |

Delovi reči pomažu jer model prepoznaje **šifre modela** (npr. Bosch kombinovani frižideri počinju sa `kg…`), pa tačno kategorizuje i nazive koji sadrže samo brend i šifru.

### 🤖 Poređenje modela (TF-IDF reči + parovi reči)
| Model | Tačnost | F1 macro |
|---|---|---|
| **Linear SVM** | **96,45%** | **96,56%** |
| Logistic Regression | 95,21% | 95,38% |
| Multinomial Naive Bayes | 94,36% | 94,04% |

Linear SVM je izabran kao najtačniji i vrlo brz model (treniranje traje nekoliko sekundi).

---

## ⚠️ Ograničenja i ideje za poboljšanje

- ❄️ Većina preostalih grešaka (oko 62%) je između sličnih kategorija **Fridges / Freezers / Fridge Freezers**. Ideja: poseban model samo za ove tri kategorije.
- 🌍 U nemačkim nazivima je izgubljeno slovo **ü** (npr. `Kühlschrank` → `hlschrank`). Ideja: ispravka kodiranja teksta.
- ⚙️ Fino podešavanje parametara modela (npr. `C` kod Linear SVM-a) uz unakrsnu validaciju.
- 📦 Redovno dotreniravanje modela kako stižu novi proizvodi (`python train_model.py`).

---

## 👩‍💻 Autor

**Ana Tanasijević** – [GitHub: AngieAna](https://github.com/AngieAna)
