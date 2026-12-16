# Validation de la refonte web

## Première visite

L’accueil présente une [démonstration animée](images/accueil-demo.webp) de 10,5 secondes. La page anime directement les découpes SVG d’une même illustration. Le fichier WebP sert uniquement à documenter le rendu. La démonstration ne demande aucun accès à la caméra et ne lance aucune recherche.

Après `npm run build`, la commande `npm run test:e2e` vérifie les trois emplacements, la boucle, la pause au clavier et la version fixe. Elle couvre aussi l’annulation du sélecteur, les erreurs de lecture et de stockage, la reprise d’une pièce en cours, la restauration après rechargement et le conflit entre deux onglets. [Accueil sur ordinateur](images/accueil-desktop.webp) · [Accueil sur mobile](images/accueil-mobile.webp).

## Placement et historique

Les essais d’interface simulent les réponses du worker et utilisent le vrai détourage et IndexedDB. Ils couvrent le glisser-déposer, la rotation et le redimensionnement à la souris et au toucher émulé. Ils vérifient aussi la reprise des brouillons et des propositions, le réenregistrement sans doublon et le rechargement. [Ajustement sur ordinateur](images/pose-ajustement-desktop.webp) · [Proposition incertaine sur mobile](images/pose-propositions-mobile.webp).

## Recherche ciblée des petits détails

Le worker conserve jusqu’à huit poses distinctes et affiche les pistes les moins soutenues avec la mention « Très incertain ». Pour compléter les vues générales, il cherche des ressemblances sur une copie de la référence de 320 px de côté long au maximum. Il compare les couleurs et la luminosité du motif détouré à huit échelles et 24 orientations. Pour chaque échelle, il moyenne la référence sur des zones comparables à celles de la pièce et affine ensuite les emplacements sur l’image plus nette. Une partie du budget d’affinage est réservée à chaque échelle.

Quand aucune pose générale n’atteint douze correspondances, FlexGlue vérifie au plus trois vues rapprochées issues de ce balayage et, si elle diffère, la meilleure vue trouvée par un balayage sans lissage. Près d’un bord, la vérification mesure l’encombrement de la silhouette visible. Il y a au plus neuf comparaisons par tentative, balayage général compris. L’export réutilise le profil de 69 275 267 octets.

Sur la paire privée du skate, le build en production au début de la correction (`deef9f9`) s’est abstenu après 25,3 s. Avec la présélection généralisée, Chromium 156 sur le Dell XPS 13 (`i7-8550U`, quatre threads WASM) place toujours la pièce sur la roue avant. Sept correspondances soutiennent la pose. Le parcours en affichage desktop a pris 46,9 s du clic à la fin de l’animation, dont 1,5 s de présélection. En desktop et en émulation Pixel 7 sur ce même ordinateur, le test confirme la pose, recharge la page et retrouve la pièce. Le navigateur a uniquement effectué des lectures en boucle locale.

Pour reproduire ce parcours avec les deux images privées, exécuter les commandes suivantes puis importer la référence et la photo de la pièce dans l’atelier local. Vérifier la roue avant, confirmer la pose et recharger la page. Les images et les captures restent en dehors de Git.

```bash
PIECESPOT_BUNDLE_MODELS=1 npm run build
PIECESPOT_EXPORT_ONLY=1 npm run preview
```

`PIECESPOT_EXPORT_ONLY=1 FLEXGLUE_PERF_GATE=1 npm run test:flexglue -- -g 'petit détail'` reproduit la régression publique. Le test part d’un détail de 53 × 40 px, tourne et assombrit la photo de la pièce, vérifie le passage par la recherche ciblée puis contrôle le centre, l’angle et l’échelle.

Le test `-g 'deux pièces'` a placé ses deux pièces sur les cinq vues générales. Sur le même ordinateur, l’import et la recherche ont pris 25,8 s pour la première et 15,5 s pour la seconde, avec les vues du puzzle en cache.

### Corpus reproductible

Les mêmes scènes publiques et les mêmes fichiers de test sont utilisés pour chaque comparaison. Neuf pièces sont découpées de la référence avec une pose connue. Les largeurs vont de 38 à 125 px. Le corpus comprend des rotations, de faibles changements de perspective et de lumière, deux pièces étrangères et un morceau de ciel peu distinctif. Une pose est comptée correcte si son centre est à moins de 15 % du côté de la pièce (6 px minimum), son angle à moins de 0,28 rad et son échelle à moins de 22 %. Le contrôle porte aussi sur les autres propositions qui seraient visibles et sur les requêtes du navigateur.

| Worker testé avec les vrais modèles dans Chromium | Pièces correctement placées | Pièces attendues sans proposition | Pièces mal placées | Abstentions attendues |
| --- | ---: | ---: | ---: | ---: |
| Production avant correction (`deef9f9`) | 2/9 | 6/9 | 1/9 | 3/3 |
| Recherche généralisée (`8865a2e`) | 9/9 | 0/9 | 0/9 | 3/3 |

Le worker en production proposait une pose erronée sur le détail turquoise de 38 px avec 10 correspondances dans les vues générales. La vérification locale retrouve la pose attendue avec 99 correspondances. La pièce de pierre près du bord est retrouvée avec 89 correspondances une fois son masque pris en compte. La première version du correctif (`564a7b3`) s’abstenait encore sur l’enseigne de 48 px, retrouvée avec la présélection généralisée.

Avec la liste élargie, Chromium 156 et le moteur WASM retrouvent les neuf poses attendues au premier rang. Huit de ces neuf recherches donnent trois ou quatre propositions. La pierre en bord d’image n’a qu’une pose. Dans les trois cas sans pose attendue, toutes les pistes portent la mention « Très incertain ». La troisième occurrence du motif répété, qui s’ajoute aux deux poses vérifiées, porte aussi cette mention. Du clic au résultat affiché, les recherches du corpus ont pris de 15,2 à 49,5 s sur le portable, dont 0,9 à 1,9 s pour la comparaison visuelle.

```bash
PIECESPOT_BUNDLE_MODELS=1 npm run build
PIECESPOT_EXPORT_ONLY=1 FLEXGLUE_CORPUS=1 \
  PLAYWRIGHT_JSON_OUTPUT_FILE=.qa/corpus-results.json \
  ./node_modules/.bin/playwright test --project=corpus --reporter=list,json \
  --output=.qa/corpus-results
```

Les [pièces du corpus](../tests/e2e/matching-corpus.ts) utilisent la référence historique du dépôt et les deux vues Berlin. Les vues Berlin sont installées avec `npm run models -- --samples`. Pour exécuter une seule scène, ajouter `-g 'corpus rue'`, `-g 'corpus vue-large'` ou `-g 'corpus gros-plan'`. `FLEXGLUE_CORPUS_SAMPLE=1,2` limite l’essai aux deux premières pièces de la scène.

Pour reproduire la ligne `deef9f9`, créer la version du worker correspondante et relancer le corpus avec `FLEXGLUE_CORPUS_WORKER=.qa/worker-production.mjs`. Les assertions de justesse deviennent des mesures consignées dans le JSON.

```bash
mkdir -p .qa/worker-production
git archive deef9f9 src models/flexglue.json | tar -x -C .qa/worker-production
./node_modules/.bin/esbuild .qa/worker-production/src/flexglue/worker.ts \
  --bundle --platform=browser --target=es2022 --format=esm --minify \
  --conditions=onnxruntime-web-use-extern-wasm --outfile=.qa/worker-production.mjs
```

Les mesures portent sur ce portable avec les fichiers servis localement. Les pièces très petites, uniformes ou dont les détails diffèrent beaucoup de la référence peuvent encore conduire à une abstention.

## Export PieceSpot pour Vercel

Le 4 décembre 2026, `curl -I` a confirmé que le site répondait sur `piecespot.com` et `piecespot.vercel.app`. Le worker et le binaire WASM répondaient sur le domaine Vercel. Sur le domaine public, le manifeste et les deux ONNX quantifiés renvoyaient une 404. Le serveur local trouvait ces fichiers dans `.flexglue/models/`, un dossier ignoré par Git.

`PIECESPOT_BUNDLE_MODELS=1 npm run build` produit un export autonome contenant les deux ONNX vérifiés et les licences. Le build a aussi été testé avec une source HTTPS authentifiée en boucle locale. Il a accepté les vrais fichiers et rejeté un ONNX corrompu de même taille sans émettre de manifeste. Le schéma de Vercel et les chemins des en-têtes ont été contrôlés. [Déployer sur Vercel](installation.md#déployer-sur-vercel).

`PIECESPOT_EXPORT_ONLY=1 npm run test:e2e` valide les parcours sur ordinateur et mobile émulé. La page affiche PieceSpot et propose de réessayer après une 404 sur le manifeste. Le code HTTP et le chemin sont disponibles dans la console. L’essai vérifie aussi qu’une nouvelle tentative peut réussir avec la même photo.

`PIECESPOT_EXPORT_ONLY=1 FLEXGLUE_PERF_GATE=1 npm run test:flexglue` permet de reproduire les cinq essais qui ont réussi dans Chromium avec les ONNX pris uniquement dans `out/`. Sur le Dell XPS 13, les recherches à froid ont pris entre 24,5 et 25,5 s. La pièce suivante sur le même puzzle a pris 14,8 s.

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
| Profil navigateur 224 | ONNX opset 18 et `com.microsoft` opset 1. Le descripteur contient 72 `MatMulNBits` et 48 `DequantizeLinear` pour les convolutions. Le matcher contient 75 `MatMulNBits`. L’attention utilise `MatMul` et `Softmax`. |

## Conversion mobile

Le descripteur garde le backbone DINOv3 ConvNeXt-B. L’exporteur upstream produit le matcher avec `n_layers=3` et les poids de la tête correspondante. Le convertisseur vérifie sa présence dans le checkpoint. ONNX Runtime quantifie les matrices constantes en INT4 symétrique par blocs de 32, après repli des transpositions. Les filtres de convolution utilisent un facteur INT8 par canal de sortie. Les entrées, les cartes de caractéristiques et les sorties flottantes restent FP32. Les coordonnées suivent la convention upstream, des deux côtés du matcher. [Configuration des couches FlexGlue](https://github.com/cvg/FlexGlue/blob/99920296d082c9405ebfd612d674efe288e74881/README.md), [quantification ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

| Fichier du profil 224 | Octets décodés | Octets en Brotli | SHA256 du fichier décodé |
| --- | ---: | ---: | --- |
| Descripteur | 58 929 317 | 53 114 012 | `d480fa5eb66bcfc4888a453f54340a21c29f625b7c0ab8ebd7070c4f6282ea24` |
| Matcher | 10 345 950 | 9 495 332 | `6225d04ab15fdb6b8258785558c1fc5d557f4eebddf8fb0076c4beb2018740e7` |
| Binaire WASM SIMD ORT Web 1.31.1 | 14 848 852 | 3 328 918 | Fourni par le paquet npm verrouillé |

Les poids occupent 69 275 267 octets, en baisse de 87,3 % par rapport aux 546 198 352 octets du profil navigateur FP32 initial. Le transfert négocié des poids et du binaire WASM représente 65 938 262 octets, hors petits fichiers JavaScript et manifeste. Le débit de la première visite influe sur le temps visible. L’installation vérifie les empreintes des modèles bruts et décompressés. Le navigateur vérifie la taille décodée et le SHA256 avant d’ouvrir chaque graphe. Deux conversions indépendantes de l’archive et du checkpoint ont produit les mêmes SHA256. Un essai d’installation du matcher à deux couches a été rejeté et les modèles installés ont repassé le contrôle d’intégrité.

La recherche compare une vue globale et jusqu’à quatre tuiles chevauchantes. Elle emploie les points du masque et les mêmes contrôles géométriques pour chaque profil essayé. Les cinq cartes de référence mises en cache à 224 px occupent 3,83 Mio, hors modèles et mémoire de travail ORT. Le worker limite le nombre de recherches simultanées à une, la durée à quatre minutes et l’inactivité à deux minutes. L’annulation termine le worker.

## Choix du profil

Les mesures suivantes proviennent de Chromium 156.0.8078.4 sur Linux x86-64, Intel Core i7-8550U, WASM SIMD avec quatre threads et origine isolée. Les centres, angles et échelles attendus sont connus sur les pièces découpées. Le nombre de paires sur les vues différentes de Berlin sert de contrôle du moteur. Il ne mesure pas à lui seul la précision des poses.

| Profil essayé | Paires Berlin | Résultat ayant guidé le choix |
| --- | ---: | --- |
| FP32, 256 px, 9 couches, première version | 63 | Deux poses correctes. Worker à froid 105 à 153 s, à chaud 94 à 96 s. |
| INT8 dynamique, 160 px, 9 couches | 0 | Première pièce trouvée, petite pièce manquée, une seule occurrence du motif. |
| INT4, 192 px, 3 couches | 42 | La petite pièce et la deuxième occurrence du motif manquent. |
| INT4, 256 px, 1 couche | 48 | Trois occurrences du motif, petite pièce manquée. |
| INT4, 224 px, 2 couches | 58 | Sur la petite pièce, erreur de centre de 11,9 px et échelle sous-estimée de 27,4 %. |
| INT4, 256 px, 3 couches | 63 | Les trois contrôles initiaux passent. Worker à froid 36,6 s et à chaud 22,0 s. |
| **INT4, 224 px, 3 couches** | **49** | Profil retenu. Deux des trois occurrences du motif proposées et petite pièce retrouvée. |

L’ONNX officiel 512 × 512 a permis d’exécuter le descripteur dans le navigateur. Le matcher FP32 officiel a échoué avec `SafeIntOnOverflow() Integer overflow`. À 512 px, l’export avec `--no_fused_attention` a atteint la limite de 180 s pendant les comparaisons. La sonde WebGPU a trouvé uniquement un adaptateur logiciel SwiftShader et a été arrêtée après plus de dix minutes sans résultat. Ces observations historiques motivent le choix du runtime WASM pour le worker. Le profil de production s’exécute sur CPU.

## Mesure de bout en bout

Le chronomètre utilise l’horloge du navigateur. Il démarre juste avant l’import du fichier de pièce et s’arrête après décodage de l’image proposée, fin de l’animation et rendu, ou après affichage de l’abstention. L’essai déclenche immédiatement la recherche après le détourage. Chaque essai à froid ouvre un nouveau contexte Chromium sur le portable. Le système garde son cache de fichiers entre les essais. Le chronomètre inclut le chargement depuis le serveur statique local, la décompression, le contrôle d’intégrité et l’initialisation. À chaud, le deuxième fichier utilise les cinq cartes du même puzzle. Les données de validation sont synthétiques, créées à partir de deux images de référence distinctes.

Les deux passages du 1ᵉʳ décembre 2026 ont validé les dix exécutions en 4,6 min. Chaque durée ci-dessous est le temps de bout en bout mesuré dans le navigateur, en secondes.

| Cas | Minimum | Maximum | Vérification de la pose |
| --- | ---: | ---: | --- |
| Pièce 148 × 118 px, moteur à froid | 25,8 | 28,2 | 41 points retenus. Erreurs de centre 1,76 px, d’angle 1,99° et d’échelle 4,0 %. |
| Pièce 76 × 57 px, même puzzle à chaud | 14,8 | 16,5 | 14 points retenus. Erreurs de centre 0,22 px, d’angle 0,99° et d’échelle 8,5 %. |
| Motif répété et pièce légèrement oblique, à froid | 26,1 | 26,2 | Deux des trois occurrences visitables, centres à 4,8 et 5,1 px. |
| Seconde référence, pièce tournée et assombrie, à froid | 26,0 | 26,4 | Centre à 4,0 px, erreur d’angle 0,77° et d’échelle 2,5 %. |
| Pièce étrangère au puzzle, à froid | 25,2 | 25,6 | Abstention et absence de bouton de confirmation. |

Sur la paire Berlin, l’initialisation a pris 2,4 à 2,5 s et le calcul des deux cartes 3,2 à 3,3 s. Chacune des quatre comparaisons a produit 49 paires. Le matcher a pris 2,3 à 2,7 s. Sur les mêmes images et avec le même runtime WASM actuel, le FP32 de référence à 256 px a produit 63 paires. Son initialisation a pris 7,4 s, les deux cartes 3,7 s et le matcher 10,2 s à froid puis 9,8 s à chaud.

Sur le même processeur, le serveur de test sans en-têtes COOP/COEP a forcé le parcours WASM à un thread. L’import de la première pièce jusqu’à la pose a pris 50,6 s et celui de la seconde 29,3 s. Les contrôles de centre, d’angle et d’échelle ont tous réussi. Pour répéter cet essai, utiliser `FLEXGLUE_QA_SINGLE_THREAD=1 FLEXGLUE_PERF_GATE=1 npm run test:flexglue -- -g 'deux pièces'` sur un port libre.

### Estimation sur Pixel 9

Le 1ᵉʳ décembre 2026, trois passages supplémentaires ont placé les deux pièces tournées sur le **Dell XPS 13 9360** de ce projet. `lscpu` identifie un Intel Core i7-8550U à quatre cœurs physiques et huit threads. Chromium 156.0.8078.4 a exécuté les vrais ONNX sur quatre threads WASM. Les six poses ont passé les contrôles de centre, d’angle et d’échelle.

| Depuis l’import de la pièce jusqu’à l’affichage de la pose | Dell, passage 1 | Passage 2 | Passage 3 | Pixel 9, estimation hors téléchargement réseau |
| --- | ---: | ---: | ---: | --- |
| Première pièce, moteur démarré à froid et cinq vues du puzzle à calculer | 25,6 s | 26,1 s | 26,5 s | **Environ 30 s** (20 à 40 s) |
| Deuxième pièce du même puzzle, cinq vues en cache | 13,0 s | 15,4 s | 14,8 s | **Environ 15 s** (10 à 25 s) |

Un résultat public Geekbench 6.3.0 donne 4 045 points multicœur pour le même modèle de Dell sous Linux. Deux résultats de la même version sur Pixel 9 donnent 3 093 et 4 437 points. Cette comparaison porte sur le CPU, qui exécute FlexGlue dans le navigateur. [Dell XPS 13 9360](https://browser.geekbench.com/v6/cpu/6408286) · [Pixel 9 à 3 093 points](https://browser.geekbench.com/v6/cpu/9662629) · [Pixel 9 à 4 437 points](https://browser.geekbench.com/v6/cpu/8323573).

Pour chaque passage, le temps du descripteur et du matcher est multiplié par le rapport des scores Dell / Pixel (0,91 à 1,31). La préparation et l’affichage gardent leur durée locale. Le calcul donne 23,6 à 33,4 s pour la première pièce et 11,9 à 19,8 s pour la suivante. Les fourchettes du tableau sont élargies pour tenir compte de la chauffe et des différences d’exécution de WASM entre ARM et x86. Elles supposent quatre threads et les en-têtes COOP/COEP activés.

À la première visite, les modèles et le moteur représentent 65,9 Mo avec Brotli. Leur transfert seul demande environ 11 s à 50 Mbit/s ou 53 s à 10 Mbit/s. Une première recherche sur connexion lente peut ainsi dépasser une minute.

La commande Playwright enregistre les mesures des trois passages dans `.qa/pixel9-estimate.json`.

```bash
node scripts/build-worker.mjs --probe
PORT=4183 FLEXGLUE_PERF_GATE=1 PLAYWRIGHT_BROWSERS_PATH=.qa/browsers \
  PLAYWRIGHT_JSON_OUTPUT_FILE=.qa/pixel9-estimate.json \
  ./node_modules/.bin/playwright test --project=flexglue --reporter=list,json \
  --repeat-each=3 --output=.qa/pixel9-estimate -g 'deux pièces'
```

## Reproduire les vérifications

- La préparation des poids, les versions Python et la commande hors ligne `scripts/quantize-mobile.py` sont dans le [guide d’installation](installation.md#préparer-flexglue). `npm run models:browser -- --verify` contrôle aussi les variantes Brotli. `npm run models -- --verify --samples` vérifie les ONNX officiels et les images Berlin si ces fichiers ont été installés.
- `npm run build`, `npm run typecheck`, `npm run lint` et `TSX_DISABLE_CACHE=1 npm test` couvrent l’export statique, les types, le lint et 26 tests unitaires. Les tests de lecture des modèles exercent un corps compressé décodé, un fichier tronqué, un dépassement et une empreinte erronée de même taille.
- `npm run test:e2e` vérifie dix parcours de l’interface avec worker simulé, sur desktop 1440 × 1000 et mobile émulé Pixel 7. Les captures sont sous `test-results/workbench-*/`. Les tests couvrent notamment les pistes incertaines, les gestes au pointeur, les réglages au clavier, la reprise des brouillons et des poses enregistrées, IndexedDB et l’absence d’upload.
- `npm run test:flexglue` lance les six tests réels, dont la vérification d’un petit détail et le contrôle sur motifs répétés. Le fichier `.qa/flexglue-results.json` contient les résultats et les pièces jointes de mesure. Les captures des deux poses sont sous `.qa/flexglue-results/`. Sur cette machine le cache Chromium se sélectionne avec `PLAYWRIGHT_BROWSERS_PATH=.qa/browsers`.
- `FLEXGLUE_VARIANT=reference256 npm run test:flexglue -- -g Berlin` compare les anciens fichiers `*_web256.onnx` conservés du commit `f722d58`. `FLEXGLUE_VARIANT=official` sélectionne les FP32 v0.1. `FLEXGLUE_BACKEND=webgpu` concerne la sonde Berlin.
- `npm run test:android` exécute les mêmes assertions dans Chrome sur un Android physique. ADB ouvre deux tunnels temporaires, l’un vers Chrome, l’autre vers le site local. Chaque essai dispose de sa propre origine et de son onglet. Le test relève le modèle, la version de Chrome et l’isolation de l’origine. Il exige un Android physique et contrôle chaque durée contre 60 000 ms. Les résultats des trois passages figurent dans `.qa/android-results.json`. Si plusieurs appareils sont branchés, `ANDROID_SERIAL` sélectionne celui à tester. [Débogage USB dans Chrome](https://developer.chrome.com/docs/devtools/remote-debugging/).
- `git diff --exit-code origin/main -- run.py requirements.txt piece_image.jpg puzzle_image.jpg result.gif` vérifie la préservation du workflow historique. L’exécution de l’ancien programme requiert `backgroundremover`, absent sur cette machine.
