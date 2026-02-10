# Projets Data Assurances

### DOCUMENTATION DU JEU DE DONNÉES

#### 1. Identification
* **Nom officiel** : freMTPL2 (French Motor Third-Party Liability).
* **Composantes** :
  * `freMTPL2freq` (OpenML ID: 41214) : Données de fréquence (contrats).
  * `freMTPL2sev` (OpenML ID: 41215) : Données de sévérité (coût des sinistres).
* **Source** : Package R `CASdatasets` / OpenML.

#### 2. Origine
* **Producteur** : Grand assureur privé français.
* **Statut** : Données réelles (portefeuille authentique).
* **Confidentialité** : Source anonymisée et dates exactes masquées.

#### 3. Domaine d'application
* **Branche** : Assurance Automobile - Responsabilité Civile (RC).
* **Usage** : Modélisation actuarielle (GLM, GBM, Tarification Pure Premium).
* **Structure** : Modélisation conjointe Fréquence (Poisson) x Sévérité (Gamma/Lognormale).