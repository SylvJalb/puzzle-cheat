# Puzzle Cheat

Un atelier pour retrouver l’emplacement d’une pièce sur une image de puzzle. Importez une référence recadrée aux bords du puzzle, puis prenez ou importez une photo d’une seule pièce, à plat sur un fond uni contrastant. L’atelier affiche le détourage, propose les poses trouvées par FlexGlue et enregistre celles que vous confirmez.

L’application Next.js s’exporte en site statique. Le détourage et la recherche s’exécutent dans le navigateur. IndexedDB conserve un puzzle actif sur l’appareil, avec ses pièces confirmées. L’application fonctionne sans compte, serveur de traitement, police distante ou télémétrie.

## Utiliser le web en local

Le projet utilise Node.js 22.

```bash
npm ci
npm run build
npm run preview
```

Ouvrez [l’atelier local](http://127.0.0.1:4173). L’import, le détourage et la sauvegarde sont utilisables dès cette étape. Pour la recherche, préparez l’export FlexGlue navigateur décrit ci-dessous. Le moteur et les deux ONNX sont chargés à la demande lorsque vous cliquez sur **Rechercher sur le puzzle**.

### Préparer FlexGlue

Le profil mobile utilise le checkpoint officiel FlexGlue v0.1. Le descripteur travaille à 224 × 224 et le matcher utilise la tête entraînée de la troisième couche. Les poids des projections sont quantifiés sur 4 bits, ceux des convolutions sur 8 bits. Les deux ONNX occupent 69,3 Mo. Le serveur local les transfère en environ 62,6 Mo avec Brotli, auxquels s’ajoutent 3,3 Mo pour le binaire WebAssembly compressé. La barre de progression compte les octets de modèle effectivement décodés. Consultez les conditions du backbone avant utilisation ou hébergement. [Licence DINOv3](https://github.com/cvg/FlexGlue/releases/download/v0.1/DINOv3_LICENSE.md).

La conversion ci-dessous utilise Python 3.14 sous Linux, une seule fois sur l’ordinateur. Le script contrôle le SHA256 de l’archive upstream et du checkpoint avant l’export, puis celui de chaque ONNX. L’inférence s’exécute dans le navigateur du visiteur.

```bash
npm run models -- --accept-dinov3 --checkpoint --samples
mkdir -p .qa
curl -fsSL https://codeload.github.com/cvg/FlexGlue/tar.gz/99920296d082c9405ebfd612d674efe288e74881 -o .qa/flexglue-upstream.tar.gz
python3 -m venv .qa/onnx
.qa/onnx/bin/python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.qa/onnx/bin/python -m pip install onnx==1.23.2 onnxscript==0.7.2 onnx-ir==1.1.0 onnxruntime==1.32.0 numpy==2.5.5 protobuf==7.36.2 opencv-python-headless==5.1.0.95
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 .qa/onnx/bin/python scripts/quantize-mobile.py
npm run models:browser -- .qa/mobile
npm run models:browser -- --verify
```

Le serveur local associe `.flexglue/models/` au chemin `/models/`. Pour un hébergement statique à la racine d’une origine HTTPS, les fichiers nécessaires sont le manifeste `flexglue-mobile.json`, les deux ONNX qu’il désigne et l’export `out/`. Les variantes `.br` se servent avec la négociation `Accept-Encoding`, `Content-Encoding: br` et `Vary: Accept-Encoding`. Les noms des ONNX contiennent leur empreinte pour permettre un cache HTTP immutable. Servez le manifeste avec revalidation. COOP `same-origin` et COEP `require-corp` activent le WASM multithread. Les conditions de redistribution des poids figurent dans le [rapport de validation](docs/validation.md).

### Tests

```bash
npx playwright install chromium
npm run lint
npm run typecheck
npm test
npm run build
npm run test:e2e
npm run test:flexglue
```

`test:e2e` couvre l’interface avec des réponses FlexGlue simulées sur desktop et mobile émulé. `test:flexglue` lance Chromium avec les ONNX réels. `FLEXGLUE_PERF_GATE=1 npm run test:flexglue` impose moins de 60 s pour chaque pièce, du début de l’import à la fin de l’animation ou à l’affichage de l’abstention.

Sur Pixel 9, l’estimation est d’environ **30 s pour la première pièce et 15 s pour la suivante** sur le même puzzle, avec quatre threads WASM et hors téléchargement initial. [Mesures et méthode d’estimation](docs/validation.md#estimation-sur-pixel-9).

Un banc facultatif permet aussi de mesurer un Android physique. Avec le débogage USB autorisé et Chrome ouvert sur l’appareil déverrouillé, `npm run test:android` teste trois passages via un tunnel vers le serveur local et consigne le modèle, la version de Chrome et les durées.

## Outil Python historique

`run.py`, ses dépendances et ses images d’exemple sont disponibles pour le workflow d’origine, qui détoure avec BackgroundRemover et compare les points avec ORB.

```bash
python -m pip install -r requirements.txt
python ./run.py --puzzle-image-path ./puzzle_image.jpg --piece-image-path ./piece_image.jpg --number-assembly-pieces 2
```

Consultez `python ./run.py -h` pour les options et [result.gif](result.gif) pour le résultat historique.
