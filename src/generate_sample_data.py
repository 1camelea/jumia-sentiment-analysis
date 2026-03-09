"""
generate_sample_data.py
-----------------------
Generate a realistic sample dataset of Jumia Morocco reviews
in French / Darija mix — for development and testing when
live scraping is unavailable.

Run:
    python src/generate_sample_data.py
"""

import pandas as pd
import random
import os

random.seed(42)

# ── REVIEW TEMPLATES ──────────────────────────────────────────────────────────
# Mix of French, Darija (Latin script), and Arabizi — realistic for Jumia Morocco

POSITIVE_REVIEWS = [
    "Très bon produit, je suis très satisfait de mon achat. Livraison rapide.",
    "Mzyan bzzaf, khdma mezyana w livraison sria3a. Kanawssi biha.",
    "Product is excellent, exactly as described. Happy with Jumia service.",
    "Qualité super, prix raisonnable. Je recommande vivement à tout le monde.",
    "Wselni f waqto, l emballage kien zwine. Machi mochkil, kolchi tamam.",
    "Parfait ! Fonctionne très bien depuis le premier jour. Rien à dire.",
    "Mezyan had l article, kolchi khdm b kher. Chokran Jumia.",
    "Bonne qualité pour le prix. Livraison en 2 jours seulement, impeccable.",
    "J'adore ce produit ! Conforme à la description, rien à redire.",
    "Marayana bzzaf, khdma kwaysa w taman mzyan. Ghir sakkoum.",
    "Super produit, très résistant. Ma famille est ravie de cet achat.",
    "Livraison rapide, produit conforme. Je suis client fidèle de Jumia.",
    "Zwine bzzaf had l article, chritouh mn jumia w ana msar7. Kanawssi.",
    "Excellent rapport qualité-prix. Emballage soigné, produit intact.",
    "Khdm mezyan, mabghitch ghir hada. Shokran l team dyel jumia.",
    "Très satisfait, comme sur la photo. Service client au top.",
    "Had l produit zwine bzzaf, sria3 f livraison w taman mzyan. Merci.",
    "Bon produit, solide et durable. Je le recommande sans hésitation.",
    "Mzyan had chi, wselni sria3 w ma3ndoch chi mochkil. 5 étoiles.",
    "Super expérience d'achat sur Jumia ! Tout s'est bien passé.",
    "Parfait pour l'utilisation quotidienne. Prix abordable et bonne qualité.",
    "Kont mkhayyef ndiro commande ligne, walakin kolchi tamam. Satisfied.",
    "Très bon article ! Correspond bien à la description. Je rachèterai.",
    "Had l produit 3jebni bzzaf, zwine f l 9iyam w f sso3r. Recommandé.",
    "Produit de qualité, livraison dans les délais. Très bonne expérience.",
]

NEUTRAL_REVIEWS = [
    "Produit correct mais pas exceptionnel. Livraison un peu longue.",
    "Mzyan normale, machi zwin bzzaf walakin kafi. Livraison tardé chwiya.",
    "Pas mal pour le prix. Quelques petits défauts mais dans l'ensemble OK.",
    "3adi had l article, machi kter wala a9al. Ki 3ndkom wakt chrio.",
    "Correct, mais j'attendais mieux pour ce prix. Emballage un peu abîmé.",
    "La qualité est acceptable, rien de spécial. Livraison normale.",
    "Wakha mzyan, walakin kan mstans shwiya ahsen. Dans l'ensemble bien.",
    "Moyen, ni bien ni mal. Correspond à la description basique.",
    "Article reçu en bon état mais le délai de livraison était de 5 jours.",
    "Bof, pas impressionné mais pas déçu non plus. Qualité standard.",
    "Had chi 3adi, machi zwine w machi khayb. Prix raisonnable au moins.",
    "Produit comme décrit mais assez basique. Service de livraison correct.",
    "Ma 3jebniach bzzaf walakin ma ghletch. Fiha w fiha.",
]

NEGATIVE_REVIEWS = [
    "Très déçu ! Le produit ne correspond pas du tout à la description.",
    "Khayb bzzaf had chi, machi ki limage. Bghit nrddo walakin service khayb.",
    "Produit de mauvaise qualité, cassé dès la première utilisation. Arnaque !",
    "Weslni l article mkser, l emballage kien dyer. Machi normal had chi.",
    "Ne fonctionne pas ! J'ai essayé de contacter le service client sans succès.",
    "Très mauvaise expérience, produit défectueux et livraison en retard.",
    "Ghachi bzzaf, l article machi ki lwsf. Ma nchrilich mn jumia mra okhra.",
    "Qualité catastrophique, le produit a lâché après 2 jours seulement.",
    "Khab danni bzzaf, kan mstans shi 7aja ahsen. L matière kient rdiya.",
    "Arnaque totale ! Produit non conforme et remboursement refusé.",
    "L khadma dial support khayba bzzaf, ma3aounich. Déçu de Jumia.",
    "Produit complètement différent de la photo. Très mauvaise qualité.",
    "3 jours pour la livraison puis produit cassé. Inadmissible !",
    "Ghachi w khayb, mabghitch nchri mn had l site mra okhra. Arnaque.",
    "Service client inexistant, produit défectueux. À éviter absolument.",
    "Weslni article khrij 3la description. Déçu et en attente de remboursement.",
    "Produit bon marché qui se voit. La qualité est très en dessous du prix.",
    "Khayb bzzaf, had l article machi ki l sora. Ma nwssihouch l 7edd.",
]

PRODUCT_NAMES = [
    "Samsung Galaxy A15", "Tecno Spark 20C", "iPhone 13 (reconditionné)",
    "Machine à laver Beko 7kg", "Réfrigérateur LG 300L",
    "Nike Air Max 270", "Adidas Ultraboost 22",
    "Robe d'été femme", "Djellaba homme marocaine",
    "Shampoing L'Oréal Elvive", "Crème Nivea visage",
    "Casque Bluetooth JBL", "Écouteurs sans fil",
    "Table basse salon", "Coussin décoratif",
    "Poêle Tefal 28cm", "Service à thé marocain",
    "Chaussures enfant", "Cartable scolaire",
    "Parfum Dior (tester)", "Montre homme",
]


def generate_dataset(n_positive=300, n_neutral=150, n_negative=250) -> pd.DataFrame:
    """Generate a balanced-ish synthetic dataset."""
    rows = []

    for text in random.choices(POSITIVE_REVIEWS, k=n_positive):
        rows.append({
            "text": text,
            "stars": random.choice([4, 5]),
            "sentiment": "positive",
            "product": random.choice(PRODUCT_NAMES),
        })

    for text in random.choices(NEUTRAL_REVIEWS, k=n_neutral):
        rows.append({
            "text": text,
            "stars": 3,
            "sentiment": "neutral",
            "product": random.choice(PRODUCT_NAMES),
        })

    for text in random.choices(NEGATIVE_REVIEWS, k=n_negative):
        rows.append({
            "text": text,
            "stars": random.choice([1, 2]),
            "sentiment": "negative",
            "product": random.choice(PRODUCT_NAMES),
        })

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def main():
    os.makedirs("data", exist_ok=True)
    df = generate_dataset()
    path = "data/raw_reviews.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")

    print(f"✅ Sample dataset generated: {len(df)} reviews → '{path}'")
    print(f"\nDistribution:\n{df['sentiment'].value_counts().to_string()}")
    print(f"\nSample rows:\n{df[['text','stars','sentiment']].head(5).to_string()}")


if __name__ == "__main__":
    main()
