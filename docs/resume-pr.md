# Atelier de puzzle et FlexGlue quantifié

**Prêt pour la revue de Foreman.** Sur Pixel 9, le délai estimé est d’environ 30 s pour la première pièce et 15 s pour la suivante, avec quatre threads WASM et hors téléchargement initial. [Mesure locale et extrapolation](validation.md#estimation-sur-pixel-9).

L’atelier Next.js statique importe une référence et détoure localement la photo d’une pièce. Il anime les poses trouvées, permet de parcourir les hypothèses et sauvegarde les confirmations dans IndexedDB. Une nouvelle référence valide remplace le puzzle après confirmation. Le dépôt conserve l’outil Python historique, ses fixtures et les deux skills du projet.

FlexGlue utilise le checkpoint officiel épinglé, le descripteur DINOv3 et la tête entraînée de la troisième couche. La quantification locale INT4/INT8 ramène les deux ONNX de 546,2 à 69,3 Mo. Le serveur statique transfère 62,6 Mo de modèles avec Brotli. Le worker vérifie leurs SHA256 et réutilise cinq descripteurs de référence sur la pièce suivante.

La compilation statique, TypeScript, le lint, 14 tests unitaires et six parcours d’interface passent. Les cinq tests réels passent deux fois dans Chromium WASM sur un Core i7. Sur ces deux passages, la première pièce prend 25,8 à 28,2 s et la suivante 14,8 à 16,5 s. Les essais retrouvent la petite pièce tournée, deux occurrences d’un motif, ainsi qu’une pièce assombrie d’une seconde référence. Le moteur s’abstient pour une pièce étrangère. Le banc mesure de l’import à la fin de l’animation et vérifie le seuil de 60 s pour chaque pièce. Le profil de production utilise le CPU. [Commandes, mesures et limites](validation.md).
