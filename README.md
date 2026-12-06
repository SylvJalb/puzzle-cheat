# PieceSpot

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

Le serveur local associe `.flexglue/models/` au chemin `/models/`. Pour assembler un export autonome à partir des fichiers installés et le tester sans cet accès, exécutez les deux commandes suivantes.

```bash
PIECESPOT_BUNDLE_MODELS=1 npm run build
PIECESPOT_EXPORT_ONLY=1 npm run preview
```

### Déployer sur Vercel

Vercel sert le dossier `out/`. Un build Git standard fournit déjà l’interface et le moteur du navigateur. Les deux fichiers ONNX se préparent à part et doivent être fournis au build pour activer la recherche. Vérifiez les conditions de la licence DINOv3 avant leur mise à disposition. Le build vérifie la taille et le SHA256, puis place dans `out/models/` les deux ONNX, le manifeste généré et les copies des licences DINOv3 et FlexGlue. [Licence DINOv3](models/licenses/DINOv3_LICENSE.md).

Pour les déploiements automatiques depuis Git, placez les deux ONNX quantifiés dans un stockage HTTPS en conservant leurs noms épinglés. Sur Hugging Face, joignez les licences au dépôt de modèles et utilisez `https://huggingface.co/<compte>/<dépôt>/resolve/<révision>/` comme valeur de `PIECESPOT_MODELS_URL`. La révision complète fixe les fichiers utilisés. Le build suit les redirections HTTPS du téléchargement. Un dépôt public se lit sans jeton. [URL de téléchargement Hugging Face](https://huggingface.co/docs/huggingface_hub/package_reference/file_download#huggingface_hub.hf_hub_url).

Vous pouvez aussi utiliser un stockage Vercel Blob privé relié au projet PieceSpot. Utilisez les chemins indiqués afin de conserver les noms épinglés. [Vercel Blob privé](https://vercel.com/docs/vercel-blob/private-storage) · [Commandes Blob](https://vercel.com/docs/cli/blob).

```bash
npx vercel link
npx vercel blob put .flexglue/models/flexglue_descriptor_d480fa5eb66bcfc4.onnx --access private --pathname models/flexglue_descriptor_d480fa5eb66bcfc4.onnx
npx vercel blob put .flexglue/models/flexglue_matcher_6225d04ab15fdb6b.onnx --access private --pathname models/flexglue_matcher_6225d04ab15fdb6b.onnx
```

Dans **Settings → Environment Variables** sur Vercel, ajoutez `PIECESPOT_MODELS_URL` en Production et, si souhaité, en Preview. Utilisez le préfixe commun des deux URL renvoyées, par exemple `https://<identifiant>.private.blob.vercel-storage.com/models/`. Pour un Blob privé connecté, le build utilise le jeton Vercel OIDC ou le jeton Blob disponible. Pour une autre source HTTPS privée, configurez `PIECESPOT_MODELS_TOKEN` si celle-ci attend un jeton Bearer. Le navigateur lit les fichiers sur le domaine du site. Les jetons restent dans les variables du build. [Variables d’environnement Vercel](https://vercel.com/docs/environment-variables).

Relancez ensuite un déploiement. `https://piecespot.com/models/flexglue-mobile.json` doit répondre en JSON et les deux fichiers qu’il déclare doivent répondre en HTTP 200. Lancez une recherche dans l’atelier pour vérifier le parcours complet. `vercel.json` active les en-têtes COOP et COEP sur le site et le cache des noms de fichiers épinglés.

Pour un déploiement ponctuel depuis le poste où les ONNX sont déjà installés, vous pouvez aussi utiliser le déploiement précompilé. [Déploiement Vercel en ligne de commande](https://vercel.com/docs/cli/deploying-from-cli).

```bash
npx vercel pull --environment=production
PIECESPOT_BUNDLE_MODELS=1 npx vercel build --prod
npx vercel deploy --prebuilt --prod
```

Le nom public est [piecespot.com](https://piecespot.com). Chaque adresse garde ses propres puzzles sur l’appareil. Ouvrez la même adresse pour retrouver les pièces déjà confirmées.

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

`test:e2e` couvre l’interface sur desktop et mobile émulé avec des poses simulées et un chargement réellement interrompu par une réponse HTTP 404. `test:flexglue` lance Chromium avec les ONNX réels. `FLEXGLUE_PERF_GATE=1 npm run test:flexglue` impose moins de 60 s pour chaque pièce, du début de l’import à la fin de l’animation ou à l’affichage de l’abstention. Sur un export autonome, `PIECESPOT_EXPORT_ONLY=1` force le serveur de test à lire les fichiers de recherche dans `out/`.

Sur Pixel 9, l’estimation est d’environ **30 s pour la première pièce et 15 s pour la suivante** sur le même puzzle, avec quatre threads WASM et hors téléchargement initial. [Mesures et méthode d’estimation](docs/validation.md#estimation-sur-pixel-9).

Un banc facultatif permet aussi de mesurer un Android physique. Avec le débogage USB autorisé et Chrome ouvert sur l’appareil déverrouillé, `npm run test:android` teste trois passages via un tunnel vers le serveur local et consigne le modèle, la version de Chrome et les durées.

## Outil Python historique

`run.py`, ses dépendances et ses images d’exemple sont disponibles pour le workflow d’origine, qui détoure avec BackgroundRemover et compare les points avec ORB.

```bash
python -m pip install -r requirements.txt
python ./run.py --puzzle-image-path ./puzzle_image.jpg --piece-image-path ./piece_image.jpg --number-assembly-pieces 2
```

Consultez `python ./run.py -h` pour les options et [result.gif](result.gif) pour le résultat historique.
