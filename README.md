# PieceSpot

Retrouvez où placer une pièce sur l’image de votre puzzle. Importez l’image complète du puzzle et une photo de la pièce, prise de dessus sur un fond uni. Vos photos et les poses confirmées restent dans le navigateur.

[Ouvrir PieceSpot](https://piecespot.com)

![Atelier PieceSpot avec le puzzle noir et blanc, la photo du groupe de deux pièces, son détourage et la pose proposée](docs/images/atelier.webp)

_Le groupe de deux pièces est reconstitué à partir du puzzle en noir et blanc. La pose affichée est calculée dans l’atelier._

## Comment la recherche fonctionne

```mermaid
flowchart TB
    R("Image de référence<br/>Vue entière et tuiles") --> M("Comparaison des points · FlexGlue")
    P("Photo de la pièce<br/>Détourage") --> M
    M -->|Points concordants| S("Pose à confirmer<br/>Position, rotation et échelle")
    M -->|Trop peu de points| Z("Zones à agrandir<br/>Plusieurs angles et échelles")
    Z --> V("Vérification locale · FlexGlue")
    V -->|Pose plausible| S
    V -->|Accord insuffisant| A("Aucun emplacement proposé")
    classDef input fill:#f7f3e8,stroke:#9d9685,color:#27382f;
    classDef matching fill:#294b3d,stroke:#294b3d,color:#ffffff;
    classDef detail fill:#eeeade,stroke:#9d9685,color:#27382f;
    classDef outcome fill:#e1eee2,stroke:#78917c,color:#27382f;
    classDef none fill:#f3e8df,stroke:#aa8b77,color:#513724;
    class R,P input;
    class M,V matching;
    class Z detail;
    class S outcome;
    class A none;
    linkStyle default stroke:#788277,stroke-width:1.5px;
```

Les bords de la photo servent à estimer la couleur du fond et à isoler la silhouette. Quand les vues générales donnent trop peu de correspondances, PieceSpot compare la couleur et la luminosité du motif sous plusieurs angles et à plusieurs tailles. FlexGlue vérifie les zones retenues en rapprochant les points imprimés sur la pièce et sur la référence.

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
