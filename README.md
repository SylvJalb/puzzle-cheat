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

Le navigateur utilise une conversion à 256 px du checkpoint officiel FlexGlue v0.1, exportée avec `--no_fused_attention`. Les deux fichiers totalisent environ 546 Mo, auxquels s’ajoutent environ 29 Mo pour ONNX Runtime Web. L’export 512 × 512 officiel est disponible pour comparaison. Consultez les conditions du backbone avant utilisation et avant tout hébergement de poids. [Licence DINOv3](https://github.com/cvg/FlexGlue/releases/download/v0.1/DINOv3_LICENSE.md).

La préparation suivante a été effectuée sous Linux avec Python 3.14. Elle se fait une fois en local. L’archive épingle le code d’export et le script npm vérifie le SHA256 du checkpoint avant de l’installer.

```bash
npm run models -- --accept-dinov3 --checkpoint --samples
mkdir -p .qa/flexglue-upstream
curl -fsSL https://codeload.github.com/cvg/FlexGlue/tar.gz/99920296d082c9405ebfd612d674efe288e74881 -o .qa/flexglue-upstream.tar.gz
printf '%s\n' 'bb97202b194a0c87e1364cc37b96b4244e1f3edf1c92390808462c8c9e982fc8  .qa/flexglue-upstream.tar.gz' | sha256sum -c -
tar -xzf .qa/flexglue-upstream.tar.gz --strip-components=1 -C .qa/flexglue-upstream
python3 -m venv .qa/onnx
.qa/onnx/bin/python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.qa/onnx/bin/python -m pip install onnx==1.23.2 onnxscript==0.7.2 opencv-python-headless==5.1.0.95
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 .qa/onnx/bin/python .qa/flexglue-upstream/onnx/export.py \
  --weights .flexglue/models/flexglue.pth --output_dir .qa/standard256 \
  --size 256 256 --no_fused_attention
FLEXGLUE_PYTHON=.qa/onnx/bin/python npm run models:browser -- .qa/standard256
npm run models:browser -- --verify
```

Le serveur local sert les fichiers installés dans `.flexglue/models/` sous `/models/`. Pour un hébergement statique à la racine d’une origine HTTPS, l’application attend les deux ONNX `*_web256.onnx` et le manifeste `flexglue-web256.json` sous ce même chemin. Configurez les en-têtes COOP `same-origin` et COEP `require-corp` pour activer le WASM multithread. L’export `out/` contient l’application et le runtime WebAssembly. Python sert à préparer les graphes à l’installation. Les conditions de redistribution des poids sont décrites dans le [rapport de validation](docs/validation.md).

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

La suite `test:e2e` utilise de vrais imports, masques et écritures IndexedDB avec des réponses FlexGlue simulées. La suite `test:flexglue` utilise les ONNX et les images Berlin installés localement. Les captures des deux suites et les mesures sont décrites dans le [rapport de validation](docs/validation.md).

## Outil Python historique

`run.py`, ses dépendances et ses images d’exemple sont disponibles pour le workflow d’origine, qui détoure avec BackgroundRemover et compare les points avec ORB.

```bash
python -m pip install -r requirements.txt
python ./run.py --puzzle-image-path ./puzzle_image.jpg --piece-image-path ./piece_image.jpg --number-assembly-pieces 2
```

Consultez `python ./run.py -h` pour les options et [result.gif](result.gif) pour le résultat historique.
