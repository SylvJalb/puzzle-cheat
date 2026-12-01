# Validation de la refonte web

## FlexGlue

Code upstream épinglé à `99920296d082c9405ebfd612d674efe288e74881` et poids v0.1. Le code, le matcher et les têtes du descripteur sont sous MIT. Le backbone DINOv3 ConvNeXt-B a sa propre licence. Avant toute redistribution ou mise à disposition publique, il faut vérifier les conditions applicables et joindre la licence DINOv3 aux poids concernés. [README upstream](https://github.com/cvg/FlexGlue/blob/99920296d082c9405ebfd612d674efe288e74881/README.md#license), [licence DINOv3](https://github.com/cvg/FlexGlue/releases/download/v0.1/DINOv3_LICENSE.md).

| Fichier officiel v0.1 | Octets | Précision et usage |
| --- | ---: | --- |
| `flexglue_descriptor.onnx` | 359 857 243 | FP32, 512 × 512 |
| `flexglue_matcher.onnx` | 188 558 301 | FP32 |
| `flexglue_matcher_fp16.onnx` | 98 669 810 | Couches du transformer en FP16, prévu pour CUDA |
| `flexglue_matcher_early_stop.onnx` | 188 814 688 | FP32, arrêt anticipé |
| `flexglue_matcher_early_stop_fp16.onnx` | 98 926 476 | FP16, arrêt anticipé |

Les empreintes des fichiers installables et du checkpoint figurent dans [le manifeste source](../models/flexglue.json). Les deux ONNX FP32 officiels ont été vérifiés à l’installation. [Pièces jointes de la release](https://github.com/cvg/FlexGlue/releases/expanded_assets/v0.1).

Le descripteur prend `image` en RVB planaire FP32 `[1,3,S,S]` avec des valeurs dans `[0,1]`, interpolées en bilinéaire sans anticrénelage. Il produit `features` de forme `[1,256,S/8,S/8]`. Le matcher reçoit `features0/1`, `kpts0/1` de forme `[1,N,2]`, `image_size0/1` de forme `[1,2]` ordonnée largeur, hauteur, et trois scalaires FP32 `filter_threshold`, `max_distance_px` et `min_covisibility`. Il renvoie `matches0` Int64 avec `-1` pour une absence de correspondance, `mscores0` et `covisibility_score`. Les coordonnées partent du coin supérieur gauche. Le premier centre de pixel est `(0.5, 0.5)`. Les décalages de marge et de tuile sont retirés ou ajoutés dans le repère d’origine avant l’estimation de la pose. [Exemple ONNX upstream](https://github.com/cvg/FlexGlue/blob/99920296d082c9405ebfd612d674efe288e74881/onnx/match_pair.py).

| Graphe analysé | Opérateurs observés |
| --- | --- |
| Descripteur officiel | ONNX opset 18, notamment `Conv`, `Resize`, `LayerNormalization`, `MatMul` et `Erf` |
| Matcher officiel FP32 | ONNX opset 18 avec 36 `com.microsoft::MultiHeadAttention`, ainsi que `GridSample`, `TopK` et `LayerNormalization` |
| Export navigateur 256 | ONNX opset 18. L’attention utilise `MatMul` et `Softmax`. On retrouve `GridSample`, `TopK` et `Erf` dans le matcher. |

Le navigateur utilise le même checkpoint FP32 recompilé par l’exporteur upstream avec `--size 256 256 --no_fused_attention`. L’installation contrôle l’interface des graphes et enregistre le SHA256 de chacun dans le manifeste local. L’exécutable WebAssembly ORT 1.31.1 ajoute 28 747 738 octets, en dehors de la progression des poids. [Exporteur upstream](https://github.com/cvg/FlexGlue/blob/99920296d082c9405ebfd612d674efe288e74881/onnx/export.py).

| Export navigateur mesuré | Octets | SHA256 |
| --- | ---: | --- |
| `flexglue_descriptor_web256.onnx` | 359 445 036 | `f46f1f2394cdc04406dfe491285f284e5dab351ce1317dec87cba06ef3bccf36` |
| `flexglue_matcher_web256.onnx` | 186 753 316 | `1d6f7fe3267caeb66da69ed6b60a8292004b2bf2c99f49852f47941e5a1e672f` |

## Mesures navigateur

Chromium 156.0.8078.4 sans interface graphique sur Linux x86-64, Intel Core i7-8550U, WASM à quatre threads et origine isolée. Les durées incluent la charge de la machine locale.

| Essai | Résultat observé |
| --- | --- |
| Berlin, ONNX Runtime Web, export 256 | 63 paires à froid et à chaud. Initialisation et lecture locale 11,1 s, deux descripteurs 6,4 s, matcher 17,3 s pour chaque passage au dernier essai. |
| Berlin, officiel 512, WASM | Descripteur exécuté. Le matcher a échoué avec `SafeIntOnOverflow() Integer overflow`, y compris avec l’arène et le plan mémoire désactivés. |
| Berlin, matcher standard réexporté à 512 | Les descripteurs ont été calculés. L’essai a atteint sa limite de 180 s pendant les comparaisons. |
| WebGPU | Aucun adaptateur matériel exposé. Avec SwiftShader, Chromium a trouvé un adaptateur logiciel. L’inférence a été arrêtée après plus de dix minutes sans résultat. |
| Pièce synthétique 148 × 118 px de la référence du dépôt | Recherche à froid en 105 à 153 s. Erreur de centre 1,4 px, d’angle 0,8° et d’échelle 0,6 %. |
| Pièce synthétique 76 × 57 px sur le même puzzle | Recherche à chaud en 94 à 96 s avec cinq descripteurs de référence réutilisés. Erreur de centre 0,26 px, d’angle 0,2° et d’échelle 9 %. Les deux poses ont été confirmées. |
| Perspective légère et motif copié dans la référence | Deux poses visitables, à 5,4 et 5,8 px de deux centres connus. |

Avec `onnx/match_pair.py` et les mêmes réglages SIFT sur CPU natif (`--num_keypoints 900 --max_distance_px 7`), Berlin a donné 10 paires et une covisibilité de 0,993 à 512, et 15 paires et 0,363 à 256. Le test Web utilise une grille de points différente de SIFT. La précision des poses est mesurée séparément sur les pièces synthétiques.

La recherche traite une vue globale puis jusqu’à quatre tuiles chevauchantes. Le worker borne les dimensions, le nombre de points et la durée d’une recherche à quatre minutes. Les cinq cartes de caractéristiques de la référence occupent au plus 5 Mio, hors mémoire ORT, images et modèles. Le worker traite une recherche à la fois, est terminé à l’annulation ou au remplacement du puzzle et libéré après deux minutes sans recherche. La pose est une similitude à partir de correspondances du premier plan, affinée sur des points répartis dans la pièce. Les estimations proches sont dédupliquées. Les prises de vue obliques, les motifs répétitifs et les très petites régions restent des cas difficiles. L’inférence sur téléphone physique et sur WebGPU matériel reste à vérifier.

## Reproduire les vérifications

- `npm run build` a exporté `/` statiquement. `npm run typecheck` et `npm run lint` contrôlent l’application et les tests.
- `npm test` couvre le détourage, la géométrie, les coordonnées et le stockage. Les premiers tests ont été lancés avant l’implémentation correspondante. Dans le bac à sable, utiliser `TSX_DISABLE_CACHE=1 npm test` pour éviter le cache système de tsx.
- `npm run test:e2e` passe six parcours sur desktop 1440 × 1000 et mobile émulé Pixel 7 avec mouvement réduit. Les réponses du worker sont simulées, avec imports réels, vérification de l’alpha, navigation clavier, annulation, absence de résultat, confirmation, remplacement et rechargement. Les captures `atelier-vide.png` et `atelier-candidat.png` sont sous `test-results/workbench-*/`.
- `npm run test:flexglue` passe les trois tests réels en 6,8 min sur cette machine. La suite utilise Berlin et des pièces synthétiques découpées depuis l’image existante, avec centre, rotation et échelle connus. Les captures sont sous `.qa/flexglue-results/`. Les requêtes Playwright sont vérifiées pour confirmer l’absence d’upload et le chargement à la demande.
- `npm run models -- --verify --samples` vérifie les FP32 officiels et Berlin. `npm run models:browser -- --verify` vérifie les artefacts navigateur. Les étapes de conversion sont dans le [README](../README.md#préparer-flexglue).
- Pour sonder l’original, exécuter `FLEXGLUE_VARIANT=official npm run test:flexglue -- -g Berlin`. Pour sonder WebGPU, utiliser `FLEXGLUE_BACKEND=webgpu` et, pour le diagnostic logiciel uniquement, `FLEXGLUE_SOFTWARE_GPU=1`.
- `git diff --exit-code origin/main -- run.py requirements.txt piece_image.jpg puzzle_image.jpg result.gif` et la compilation syntaxique Python confirment la préservation du workflow historique. `python3 run.py -h` requiert `backgroundremover`, absent de l’environnement de validation.

Le bac à sable a bloqué `curl -fIL --connect-timeout 5 --max-time 10 https://raw.githubusercontent.com/cvg/FlexGlue/99920296d082c9405ebfd612d674efe288e74881/README.md` avec `Could not resolve host`, et `npm install --offline --no-audit --no-fund` a échoué avec `ENOTCACHED`. Les lectures GitHub, `npm install --no-audit --no-fund --cache .qa/npm`, `PLAYWRIGHT_BROWSERS_PATH=.qa/browsers npx playwright install chromium` et les tests avec serveur sur loopback ont abouti après approbation. Les captures, dépendances locales et poids restent dans les répertoires ignorés.
