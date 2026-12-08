# Annotations de chute (optionnel mais recommandé)

`fall_intervals.csv` : une ligne par vidéo CHUTE, avec l'intervalle (en secondes
depuis le début de la vidéo) où la personne tombe réellement.

    stem,t_start,t_end
    moi_IMG_9788_train_00,0.8,1.6

Sans ce fichier, TOUTES les fenêtres d'une vidéo CHUTE sont étiquetées CHUTE, y compris
celles où la personne est encore debout : l'étiquette est alors bruitée et le F1 de la
classe CHUTE est sous-estimé. Avec ce fichier, les fenêtres hors de l'intervalle sont
simplement ignorées (ni positives ni négatives).
Pour trouver t_start / t_end : ouvrir la vidéo dans un lecteur, noter l'instant où le
corps commence à basculer et celui où il touche le sol.
