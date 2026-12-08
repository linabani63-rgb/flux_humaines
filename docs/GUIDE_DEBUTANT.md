# Guide pas à pas (pour comprendre ET exécuter le projet)

Objectif : savoir **ce que fait chaque étape**, **pourquoi**, et **quelle commande lancer**.
Toutes les commandes se lancent depuis la racine du projet (PowerShell, environnement virtuel activé,
Python 3.11) : `pip install -r requirements-core.txt`.

## 0. L'idée générale en 5 lignes

1. MediaPipe regarde chaque image et donne **33 points** du corps (épaules, hanches, genoux…).
2. À partir de ces points on calcule **où est la personne** (centre des hanches), **à quelle vitesse** elle va
   et **si son tronc est penché**.
3. On compare sa position à des **zones** dessinées par vous : interdite / autorisée.
4. Un **classifieur** décide : immobile, marche, court, tombe. Deux versions : des **règles** (seuils) et un
   **MLP** (petit réseau de neurones qui apprend les seuils tout seul).
5. Le tout produit une **vidéo annotée**, un **journal d'alertes** et des **graphiques**.

## 1. Vérifier que tout fonctionne (2 min)

```powershell
python run_all_tests.py
```
Doit afficher `OK`. Ces tests utilisent des squelettes **synthétiques** (générés par le code) :
ils vérifient que la logique est correcte, **pas** que le système marche sur vos vidéos réelles.

## 2. Dessiner les zones (WP2)

```powershell
python src/zones/draw_zones.py data/raw/videos/ma_video.mp4
```
Clic gauche = sommet. `F` termine un polygone **interdit**, `A` **autorisé**, `L` passe en mode ligne (2 clics),
`S` enregistre `data/zones/zones.json`. Les coordonnées sont **normalisées** (0 à 1) : elles restent valables
si la résolution change.

## 3. Analyser UNE vidéo avec les règles (le plus simple)

```powershell
python src/run_surveillance.py data/raw/videos/ma_video.mp4
```
Résultats dans `outputs/reports/surveillance/ma_video/` :

| Fichier | À quoi il sert |
|---|---|
| `ma_video_annotee.mp4` | la démonstration (boîte, `P1 | MARCHE`, zone, bannière d'alerte) |
| `journal_alertes.csv` | qui/quoi/quand : à ouvrir dans Excel |
| `rapport_flux.json` | les chiffres du bilan |
| `carte_chaleur.png` | où la personne est restée le plus longtemps |
| `rapport_flux.png` | vitesse, inclinaison du tronc, comportement et zone dans le temps |

Option vie privée : `--privacy skeleton` (fond noir, seul le squelette est visible) ou `--privacy blur`.

## 4. Entraîner le MLP (WP5) — 3 commandes

**a) Extraire les squelettes une fois pour toutes** (long : MediaPipe passe sur chaque vidéo)
```powershell
python src/model/build_landmark_cache.py --video-root data/raw/videos/external_dataset
```
Crée `data/processed/landmarks/` (un fichier `.npz` par vidéo) et `index.csv` avec le découpage train/val/test.
Par défaut : vidéos de qualité `ok` seulement, et le dossier `immobile/moi_IMG_9785` est **écarté**
(votre rapport de calibrage montre qu'on y voit une personne qui marche).

**b) Entraîner**
```powershell
python src/model/train.py
```
Ce qui se passe : chaque vidéo est découpée en **fenêtres de 1 s** ; chaque fenêtre devient **840 nombres**
(30 images × 28 valeurs) ; le réseau ajuste ses poids pour minimiser l'erreur ; on garde l'epoch où le **F1
de validation** est le meilleur. Lisez la table « classe / train / val / test » affichée au début : si une
classe a très peu de fenêtres, le résultat sera peu fiable.

**c) Évaluer sur le test et comparer aux règles**
```powershell
python src/model/evaluate.py
```
Produit `outputs/reports/model/EVALUATION_TEST.md` + matrices de confusion. **Ne relancez pas l'entraînement
en regardant le test pour « améliorer » le score** : ce serait tricher (le test ne sert qu'à la fin).

Ensuite : `python src/run_surveillance.py ma_video.mp4 --engine mlp`.

## 5. Webcam en temps réel

```powershell
python src/run_surveillance.py --webcam 0
```
`Q` pour quitter. Les fps s'affichent en bas à gauche (cible du sujet : ≥ 15 fps). La décision webcam est
**causale** (elle n'a pas le futur) : le label peut avoir ≈ 0,5 s de retard par rapport à l'analyse hors ligne.

## 6. Lire les résultats sans se tromper

* **Accuracy** : part de bonnes réponses. Trompeuse si une classe domine.
* **Précision** (de ce que j'annonce, combien est juste) / **rappel** (de ce qui existe, combien je trouve) /
  **F1** (compromis des deux). Pour la **chute**, le rappel compte plus : rater une chute est grave.
* **Matrice de confusion** : ligne = réalité, colonne = prédiction. Hors diagonale = erreurs ; elle dit *quelles
  classes se confondent* (souvent marche ↔ course).
* **F1 de test parfait (1,00)** = méfiance : trop peu de données ou fuite entre train et test.

## 7. Pièges déjà identifiés dans VOS données

1. `immobile/moi_IMG_9785_*` : on y voit marcher → écartés par défaut.
2. Peu de personnes différentes : le MLP peut apprendre « la personne » plutôt que « le mouvement ».
3. CHUTE : sans `data/annotations/fall_intervals.csv`, les fenêtres où la personne est debout avant de tomber
   sont aussi étiquetées « chute ».
4. Les 98 + 100 vidéos KTH marche/course sont rejetées par l'audit (pose mal détectée) : normal, elles ne servent pas.
5. Le détecteur de chute lit l'inclinaison **dans l'image** : une chute face caméra est mal vue.

## 8. Ce qu'il faut savoir expliquer à la soutenance

* Pourquoi on **centre sur les hanches** et on **divise par le tronc** (invariance à la position et à la taille).
* Pourquoi la **vitesse des hanches** est ajoutée au vecteur (le centrage l'efface sinon).
* Pourquoi le découpage est **par vidéo** (sinon le test ressemble à l'entraînement).
* Pourquoi on a **la propagation arrière écrite à la main** et comment on l'a vérifiée (`test_mlp.py`, gradient check).
* Les limites : 2D, une personne, peu de données, étiquettes de dossier.
