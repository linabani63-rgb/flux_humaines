# Cahier des charges — Projet 2 : Analyse cinématique des flux humains

**Sécurisation passive de zones restreintes avec MediaPipe** · ISTIC Borj Cédria · GLSI3 · Mini projet Data Science 2026-2027 · Binôme · 6 semaines

> Ce document **précise et complète** le sujet de l'enseignant. Les ajouts sont signalés par **[Précision]**
> (point que le sujet laisse ouvert et que nous fixons ici) ou **[Ajout]** (exigence supplémentaire).

---

## 1. Contexte et objectif

Surveiller **sans intervenir** un local sensible (salle serveur, atelier, chantier, laboratoire) : détecter une
**présence en zone interdite**, un **comportement anormal** (course, stationnement prolongé) et une **chute**, puis
**alerter**. Seul le **squelette** est exploité : aucun visage n'est reconnu ni conservé.

Entrée : vidéo (fichier ou webcam). Sortie : **vidéo annotée** (boîte englobante + étiquette par personne),
journal d'alertes CSV, carte de chaleur, rapport de flux.

## 2. Précisions apportées au sujet

### 2.1 Qu'est-ce que « l'identifiant » d'une personne ? **[Précision]**

Le sujet demande une étiquette « identifiant » sans la définir. Nous la définissons ainsi :

| Élément | Définition |
|---|---|
| **Identité visuelle** | le **squelette** : 33 points articulaires MediaPipe (x, y, z, visibilité). Aucun visage. |
| **Identifiant affiché** | un numéro de piste anonyme `P1`, `P2`… attribué par le suivi ; il ne désigne **jamais** une personne réelle. |
| **Boîte englobante** | calculée **à partir des points articulaires** (min/max des points visibles + marge 8 %). |
| **Points clés utilisés** | nez, épaules, coudes, poignets, hanches, genoux, chevilles (13 points) pour le MLP ; centre des hanches pour la position. |

Version de base : **une seule personne** (`P1`). Extension : plusieurs personnes (voir §8).

### 2.2 Comportements à détecter, définitions mesurables **[Précision]**

Le sujet cite « course, stationnement, chute » ; l'énoncé du binôme demande de savoir si la personne
**court, marche, reste immobile ou tombe**. Quatre classes, plus une réponse « je ne sais pas » :

| Classe | Définition opérationnelle | Mesures (fenêtre de 1 s) |
|---|---|---|
| `IMMOBILE` | La personne reste en place (debout ou assise), corps quasi statique. | vitesse des hanches ≤ 0,25 tronc/s **et** énergie corporelle ≤ 0,45 |
| `MARCHE` | Déplacement régulier à vitesse modérée. | vitesse ≥ 0,35 tronc/s et énergie ≥ 0,35 |
| `COURSE` | Déplacement rapide, grande amplitude des jambes. | vitesse ≥ 2,5 tronc/s et énergie ≥ 1,5 |
| `CHUTE` | **Bascule rapide** debout → au sol (≤ 1,2 s), hanches qui descendent d'au moins 0,5 longueur de tronc, position maintenue ≥ 0,4 s. | inclinaison du tronc de ≤ 25° à ≥ 55° **ou**, pour une chute vers la caméra, écrasement vertical du tronc à ≤ 0,35 de sa hauteur debout ; hanches finissant à ≤ 0,35 de leur hauteur debout au-dessus des chevilles (distingue une chute d'un geste pour ramasser un objet, test ignoré si les chevilles sont invisibles) |
| `INCONNU` | Pose absente ou mesures contradictoires. Choix conservateur : mieux vaut « inconnu » qu'une fausse certitude. | — |

La vitesse est exprimée en **longueurs de tronc par seconde** (indépendante de la caméra et de la distance) ;
la conversion en m/s n'est faite que si l'échelle est calibrée (`PIXELS_PER_METER`).
Les seuils sont **calibrés sur nos vidéos** (`outputs/reports/behavior/calibration_ok/RAPPORT_CALIBRAGE.md`).
Ils ne sont pas universels : à recalibrer pour une autre caméra.

### 2.3 Zones et règles d'alerte **[Précision]**

Le sujet parle d'une « zone restreinte » unique. Nous gérons **plusieurs zones** (`data/zones/zones.json`) :

| Type de zone | Effet |
|---|---|
| `forbidden` (interdite) | toute présence **confirmée** (≥ 0,2 s) déclenche `INTRUSION` |
| `authorized` (autorisée) | état `AUTORISEE`, aucune alerte |
| `blind` (aveugle) | **le logiciel n'y voit rien** : image noircie avant MediaPipe, aucun squelette, aucun événement |
| `detectable` (détectable) | zone surveillée ; dès qu'il en existe une, **tout le reste est aveugle** |
| hors de toute zone de règles | état `HORS_ZONES`, neutre |

Une zone interdite **prime** sur une zone autorisée qui la recouvre ; une zone aveugle **prime** sur une zone détectable.
La position testée est le **centre des hanches**. Les zones aveugles / détectables ne déclenchent aucune alerte : elles décident seulement de ce que le logiciel a le droit de voir (`src/zones/visibility.py`). Conséquence assumée : une chute ou une intrusion dans une zone aveugle n'est pas détectée.

| Événement | Condition | Niveau |
|---|---|---|
| `ENTREE_ZONE` / `SORTIE_ZONE` | entrée / sortie confirmée d'une zone | INFO |
| `INTRUSION` | présence confirmée en zone interdite | ALERTE |
| `STATIONNEMENT` | présence continue en zone interdite ≥ T (5 s par défaut) | ALERTE |
| `COMPORTEMENT` = COURSE | changement vers COURSE (ALERTE si en zone interdite) | AVERTISSEMENT / ALERTE |
| `CHUTE` | chute confirmée (toute zone) | **CRITIQUE** |
| `FRANCHISSEMENT` | traversée d'une ligne virtuelle (sens +/−, comptage entrées/sorties) | INFO |

Priorité d'affichage de la bannière : CHUTE > STATIONNEMENT > COURSE en zone interdite > INTRUSION > COURSE.

## 3. Exigences fonctionnelles

| Id | Exigence | Module | Test |
|---|---|---|---|
| EF1 | Extraire les 33 points (vidéo / webcam) | `pose/`, `dataset/landmark_extractor.py` | `test_landmark_extractor` |
| EF2 | Définir plusieurs zones interdites/autorisées au clic, sauvegarde JSON | `zones/draw_zones.py`, `zones/multi_zone.py` | `test_multi_zone` |
| EF3 | Détecter l'intrusion, le stationnement, compter les passages | `zones/multi_zone.py` | `test_multi_zone` |
| EF4 | Trajectoire, vitesse, accélération, direction, temps de séjour (lissage moyenne mobile) | `kinematics/motion_analyzer.py` | `test_motion` |
| EF5 | Classer IMMOBILE / MARCHE / COURSE par règles | `events/event_detector.py` | `test_event_detector` |
| EF6 | Détecter la CHUTE (hauteur des hanches + inclinaison du tronc) | `events/fall_detector.py` | `test_fall_detector` |
| EF7 | MLP **from scratch** sur séquences de 30 images, comparé aux règles | `model/` | `test_mlp`, `test_pipeline` |
| EF8 | Vidéo annotée : boîte, identifiant, état autorisé/interdit, mouvement, vitesse, zones, alerte | `visualization/video_annotator.py` | `test_surveillance` |
| EF9 | Journal CSV, carte de chaleur, rapport de flux | `run_surveillance.py`, `visualization/heatmap.py` | `test_surveillance` |
| EF10 | Mode **webcam** temps réel | `surveillance.StreamAnalyzer` | `test_surveillance` (flux simulé) |

## 4. Exigences non fonctionnelles

| Id | Exigence | Cible |
|---|---|---|
| ENF1 | Détection d'intrusion | rappel ≥ 90 % |
| ENF2 | Classifieur MLP | F1 ≥ 0,85 (par classe et macro) |
| ENF3 | Estimation de vitesse | erreur moyenne vs chronomètre, à justifier |
| ENF4 | Temps réel (CPU portable) | ≥ 15 fps |
| ENF5 | Vie privée **[Ajout]** | squelette seul, mode `--privacy skeleton` (fond noir) ou `blur`, vidéos brutes hors Git, consentement écrit, conservation limitée (loi organique n° 2004-63) |
| ENF6 | Reproductibilité **[Ajout]** | découpage par vidéo, graine fixée, tests automatiques (`python run_all_tests.py`) |
| ENF7 | Robustesse **[Ajout]** | perte de détection > 2 s : séjours fermés, aucune vitesse inventée à travers le trou |

## 5. Données (état réel de notre jeu)

Audit : `outputs/reports/dataset_audit/dataset_summary.txt` (423 vidéos).

| Classe | Vidéos exploitables (`ok`) | Remarque |
|---|---:|---|
| MARCHE | 32 | 98 vidéos KTH **rejetées** par l'audit (pose détectée sur 48 % des images en moyenne pour la classe) |
| COURSE | 12 | 100 vidéos KTH **rejetées** (pose détectée sur 32 % des images en moyenne) |
| IMMOBILE | 16 dont **9 mal étiquetées** (`moi_IMG_9785` : on y voit une personne marcher) | 7 clips de vraie immobilité (`moi_IMG_9787`) |
| CHUTE | 25 (+ 7 « à vérifier ») | clips très courts (≈ 1,6 s) ; 30 vidéos URFD + clips personnels |
| HANDWAVING | 98 | exemples négatifs : agiter la main ≠ immobile (option classe `AUTRE`) |

**Risques liés aux données (à citer dans le rapport) :**
1. Peu de vidéos par classe et peu de personnes : le MLP risque de **mémoriser** les personnes/scènes.
2. Les clips `moi_*` proviennent de **quelques enregistrements découpés** : même découpés en train/val/test,
   des clips voisins se ressemblent → les scores de test sont **optimistes**.
3. Étiquettes issues des dossiers, pas d'annotation image par image (pour CHUTE : `data/annotations/fall_intervals.csv`).
4. Chute vers la caméra : l'angle 2D du tronc est peu fiable (limite de la vue 2D) ; elle est détectée par l'écrasement vertical du tronc (`FallConfig.use_collapse_cue`). Validé sur squelettes synthétiques seulement : à confirmer sur vos vidéos.

**Amélioration recommandée [Ajout] :** filmer 3 à 5 personnes supplémentaires (≈ 20 min, scénarios scriptés du sujet,
2 angles), réserver **1 à 2 personnes entières pour le test** (jamais vues à l'entraînement).

## 6. Architecture

```
Vidéo / webcam → MediaPipe Pose (33 points) → squelette + identifiant Pn → trajectoire + cinématique
   → règles de zone (multi_zone) ─┐
   → comportement : règles OU MLP ─┼→ alertes + journal → vidéo annotée + carte de chaleur + rapport
   → détecteur de chute ──────────┘
```

Le MLP reçoit 30 images × 28 valeurs = 840 entrées : 13 articulations (x, y) **centrées sur les hanches** et
**divisées par la longueur du tronc**, + vitesse du centre des hanches (le centrage supprime le déplacement global,
cette vitesse le réintroduit). Architecture 840 → 128 → 64 → 4 (ReLU, dropout 0,2, softmax), perte entropie croisée
pondérée par classe, Adam, régularisation L2, arrêt anticipé sur le F1 macro de **validation**,
augmentation par miroir gauche/droite. Écrit en NumPy, gradients vérifiés par différences finies.

## 7. Protocole d'évaluation

1. **Découpage par vidéo** (jamais par fenêtre) : train / val / test ; le découpage `_train_/_val_/_test_` des clips est respecté.
2. Choix des hyperparamètres et de l'epoch sur la **validation uniquement** ; test lu **une fois** (`evaluate.py`).
3. Métriques : accuracy, précision / rappel / F1 par classe, F1 macro, matrice de confusion, au niveau **fenêtre** et **vidéo** (vote).
4. **Comparaison MLP vs règles** (les règles reçoivent aussi le détecteur de chute ; `INCONNU` compte comme erreur).
5. Intrusion : rappel, précision, faux positifs par minute sur scénarios scriptés.
6. Vitesse : chronométrer un trajet de distance connue, comparer à la vitesse estimée (calibration `PIXELS_PER_METER`).
7. Fréquence : fps mesuré en mode webcam sur le portable cible.

## 8. Périmètre

| Niveau | Contenu |
|---|---|
| **Minimal (sujet)** | WP1 à WP5 sur une personne |
| **Réalisé ici** | + WP6 (vidéo annotée, journal, carte de chaleur, rapport), zones multiples, lignes virtuelles, chute, mode webcam, modes de confidentialité |
| **Extensions** | plusieurs personnes (`PoseLandmarker` `num_poses > 1` ou YOLOv8 + MediaPipe ; suivi `tracking/centroid_tracker.py` déjà écrit mais non branché), LSTM / 1D-CNN, Raspberry Pi |

## 9. Livrables

Jeu de séquences étiquetées · poids du MLP (`models/`) · `zones.json` · vidéo annotée · carte de chaleur ·
dépôt Git (code, README, requirements) · rapport PDF ≤ 15 p. (template ISTIC) · vidéo de démonstration 2–3 min · soutenance 15 min.

## 10. Planning (6 semaines)

| S1 | S2 | S3 | S4 | S5 | S6 |
|---|---|---|---|---|---|
| MediaPipe + zones | Cinématique | Événements par règles + chute | Données + MLP | Évaluation, alertes, annotation | Rapport, démo, soutenance |

## 11. Correspondance avec le barème (16 pts)

| Critère | Pts | Où le montrer |
|---|---:|---|
| Pose + zones | 4 | vidéo annotée, `zones.json`, `draw_zones.py`, rappel d'intrusion |
| Cinématique correcte | 4 | `rapport_flux.png`, comparaison vitesse mesurée vs chronométrée |
| Détection d'événements | 4 | journal d'alertes, matrice de confusion des règles, chute |
| MLP from scratch + comparaison | 5 | `mlp.py`, gradient check, `EVALUATION_TEST.md` (MLP vs règles) |
| Démo | 3 | vidéo 2–3 min + webcam |

## 12. Cadre légal et éthique

Finalité pédagogique, consentement écrit des figurants, aucune reconnaissance faciale, squelette seul conservé,
vidéos brutes locales puis supprimées, conservation limitée, pseudonymes `P01`… (loi organique n° 2004-63).
Un système d'alerte automatique **ne remplace pas** une surveillance humaine : toute alerte doit pouvoir être vérifiée.
