# 🛡️ Projets Data Assurances : Tarification IARD 🚗📊

---

### 📚 DOCUMENTATION DU JEU DE DONNÉES : `freMTPL2`

#### 1️⃣ Identification & Composantes 🆔

Ce jeu de données est le standard "or" 🥇 pour la modélisation de la responsabilité civile automobile en France.

| Élément | Détails et Identifiants |
| :--- | :--- |
| **🏷️ Nom Officiel** | **`freMTPL2`** (French Motor Third-Party Liability) |
| **📉 Données "Freq"** | `freMTPL2freq` (OpenML ID: 41214) <br> *→ Focus : Combien d'accidents ?* |
| **💰 Données "Sev"** | `freMTPL2sev` (OpenML ID: 41215) <br> *→ Focus : Combien ça coûte ?* |
| **🏛️ Source** | Package R `CASdatasets` / Repository OpenML. |

---

#### 2️⃣ Origine & Fiabilité 🏢

C'est du **concret**. Nous ne travaillons pas sur des données synthétiques, mais sur le reflet d'un vrai portefeuille d'assurance.

> **⚠️ Note sur la confidentialité 🕵️‍♂️**
>
> Les données proviennent d'un **grand assureur privé français** 🇫🇷. Bien qu'authentiques, elles sont **strictement anonymisées** et les dates exactes ont été masquées pour protéger le secret industriel.

* ✅ **Statut :** Données réelles (Portefeuille authentique).
* 🔒 **Sécurité :** Source anonymisée.

---

#### 3️⃣ Domaine d'application & Architecture 🎯

L'objectif est de construire le cœur du réacteur d'une compagnie d'assurance : **le modèle de tarification (Prime Pure)**.

* **🚗 Branche :** Assurance Automobile - Responsabilité Civile (RC) 💥.
* **🧠 Usage :** Modélisation actuarielle avancée (GLM, GBM, Forêts Aléatoires...).

---

### ⚖️ Le Cœur du Modèle Actuariel : L'approche "Freq x Sev"

Pour obtenir la prime pure, nous devons modéliser conjointement deux phénomènes distincts. C'est l'équilibre classique de l'actuariat :

<div align="center">

| **Phénomène** | **Question posée** | **Loi de Probabilité typique** |
| :---: | :--- | :---: |
| **1. Fréquence** 📉 | *"Est-ce que le client va avoir un accident ?"* | Loi de Poisson 🐟 ($P(\lambda)$) |
| **❌ FOIS ❌** | | |
| **2. Sévérité** 💸 | *"Si oui, combien ça va coûter ?"* | Loi Gamma ($\Gamma$) ou Lognormale |
| **⬇️ ÉGALE ⬇️** | | |
| **PRIME PURE** 🎯 | *"Le juste prix du risque."* | (Espérance du coût total) |

</div>