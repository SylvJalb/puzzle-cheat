# PieceSpot

Retrouvez où placer une pièce sur l’image de votre puzzle. Sur la page d’accueil, cliquez sur « Commencer » et choisissez une image nette, recadrée aux bords du puzzle. Photographiez ensuite une pièce de dessus sur un fond uni. Vos photos et les poses confirmées restent dans le navigateur.

Si un puzzle est déjà enregistré, l’atelier s’ouvre directement. Cliquez sur le logo PieceSpot pour revoir la démonstration, puis sur « Reprendre mon puzzle » pour retrouver votre travail en cours.

Parcourez les propositions avec « Précédent » et « Suivant », puis glissez, tournez ou redimensionnez la pièce avant de valider sa pose. Pour reprendre une pièce enregistrée, sélectionnez-la sur le puzzle ou dans l’historique.

[Ouvrir PieceSpot](https://piecespot.com)

![Atelier PieceSpot avec le puzzle noir et blanc, la photo du groupe de deux pièces, son détourage et la pose proposée](docs/images/atelier.webp)

_Le groupe de deux pièces est reconstitué à partir du puzzle en noir et blanc. La pose affichée est calculée dans l’atelier._

## Comment la recherche fonctionne

```mermaid
flowchart TB
    R("Image de référence<br/>Vue entière et tuiles") --> M("Comparaison des points · FlexGlue")
    P("Photo de la pièce<br/>Détourage") --> M
    M --> S("Propositions classées<br/>Position, rotation et échelle")
    M --> Z("Ressemblances visuelles<br/>Plusieurs angles et échelles")
    Z -->|Appui géométrique insuffisant| V("Vérification locale · FlexGlue")
    Z -->|Pistes très incertaines| S
    V --> S
    S --> A("Ajustement et validation")
    classDef input fill:#f7f3e8,stroke:#9d9685,color:#27382f;
    classDef matching fill:#294b3d,stroke:#294b3d,color:#ffffff;
    classDef detail fill:#eeeade,stroke:#9d9685,color:#27382f;
    classDef outcome fill:#e1eee2,stroke:#78917c,color:#27382f;
    class R,P input;
    class M,V matching;
    class Z detail;
    class S,A outcome;
    linkStyle default stroke:#788277,stroke-width:1.5px;
```

Les bords de la photo servent à estimer la couleur du fond et à isoler la silhouette. PieceSpot compare aussi la couleur et la luminosité du motif sous plusieurs angles et à plusieurs tailles pour compléter la liste. Quand les vues générales donnent trop peu de correspondances, FlexGlue vérifie les zones retenues en rapprochant les points imprimés sur la pièce et sur la référence. Le placement manuel est disponible dès le détourage.

![Détail du groupe de deux pièces positionné sur l’image du puzzle](docs/images/groupe-position.webp)

## Lancer en local

Node.js 22 est requis pour lancer l’atelier en local.

```bash
npm ci
npm run build
npm run preview
```

Ouvrez [l’atelier local](http://127.0.0.1:4173).

La recherche charge à la demande les modèles FlexGlue pour navigateur. [Préparer les modèles et héberger le site](docs/installation.md) · [Tests et validation](docs/validation.md) · [Outil Python d’origine](docs/installation.md#outil-python-historique).

## Licence et attribution

Le code et la documentation originale de PieceSpot sont disponibles sous la [PieceSpot Source Available License 1.0](LICENSE.md). Vous pouvez les utiliser, les modifier et partager un fork de développement. Les usages commerciaux qui ne concurrencent pas PieceSpot sont permis, y compris l’usage interne en entreprise et les tutoriels ou démonstrations rémunérés ou sponsorisés. Une application ou un service qui réutilise le code pour proposer à des tiers la même recherche de pièces comme fonction principale demande un accord écrit préalable, même si l’accès est gratuit.

Conservez le texte de la licence et les mentions de copyright dans les copies redistribuées. Affichez le crédit [PieceSpot](https://piecespot.com) dans le README d’un fork public, l’interface d’une version hébergée autorisée ou le contenu qui présente publiquement votre réutilisation. Dans une vidéo, vous pouvez par exemple mettre « PieceSpot (https://piecespot.com) » dans la description. Si vous parlez simplement de l’outil, le lien est apprécié.

Les visuels de démonstration sont exclus de la licence PieceSpot. Les dépendances et les poids de modèles sont régis par leurs propres conditions. [Notices des composants tiers](THIRD_PARTY_NOTICES.txt).
