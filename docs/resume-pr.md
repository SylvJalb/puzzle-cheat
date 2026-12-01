# Refonte web de Puzzle Cheat

## Contenu

- Atelier Next.js statique en français avec import de la référence, prise de vue d’une pièce, détourage local et aperçu animé des poses.
- Un puzzle actif dans IndexedDB. Seules les poses confirmées sont conservées et une nouvelle référence valide remplace le puzzle après confirmation.
- FlexGlue v0.1 exécuté dans un worker avec progression, annulation et cache des descripteurs. L’export navigateur 256 px vient du checkpoint upstream épinglé, avec installation et empreintes SHA256 locales.
- Outil Python historique et images d’exemple conservés. Versionnement des deux skills du dépôt.

## Vérification

`npm run build`, `npm run typecheck`, `npm run lint`, 11 tests unitaires et six parcours Playwright avec moteur simulé passent. L’inférence réelle dans Chromium WASM a produit 63 correspondances sur Berlin, retrouvé deux pièces synthétiques tournées à des échelles différentes et proposé deux poses lors d’un essai avec motif répété et perspective légère. Le deuxième essai sur le même puzzle a réutilisé cinq descripteurs de référence. Les commandes et mesures sont détaillées dans le [rapport de validation](validation.md).

## Compatibilité et limites

Chromium de bureau avec WASM multithread a été vérifié. Le matcher officiel 512 échoue en WASM, et WebGPU matériel reste à valider. L’export navigateur pèse environ 546 Mo et les recherches mesurées durent de 94 à 153 s. La PR est prête pour une revue technique sur cette configuration. Une annonce de compatibilité mobile demande un essai d’inférence sur téléphone avec des photos de pièces physiques.
