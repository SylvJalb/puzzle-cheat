import { referencePath } from "./photos";

const berlin1 = ".flexglue/fixtures/berlin1.jpg";
const berlin2 = ".flexglue/fixtures/berlin2.jpg";

export type CorpusSample = {
  name: string;
  photo: { x: number; y: number; width: number; height: number; angle: number; magnification: number; brightness?: number; perspective?: number };
  source?: string;
  abstain?: true;
};

// Keep the coordinates fixed across comparisons. Each positive is the same printed region
// as the reference, with a known camera rotation, enlargement and lighting adjustment.
export const matchingCorpus: { name: string; reference: string; samples: CorpusSample[] }[] = [
  {
    name: "rue",
    reference: referencePath,
    samples: [
      { name: "enseigne de 48 px", photo: { x: 337, y: 180, width: 48, height: 34, angle: -0.62, magnification: 2.9, brightness: 0.84 } },
      { name: "bord gauche presque retourné", photo: { x: 63, y: 408, width: 62, height: 43, angle: 2.5, magnification: 2.5, brightness: 1.1, perspective: 0.08 } },
      { name: "grande pièce assombrie", photo: { x: 369, y: 431, width: 125, height: 98, angle: -1.14, magnification: 1.26, brightness: 0.88 } },
      { name: "neige d’une autre image", source: berlin1, abstain: true, photo: { x: 820, y: 680, width: 62, height: 48, angle: 0.7, magnification: 2.4 } },
    ],
  },
  {
    name: "vue-large",
    reference: berlin1,
    samples: [
      { name: "flèche fine sur ciel", photo: { x: 452, y: 352, width: 45, height: 31, angle: 1.37, magnification: 3.2, brightness: 0.86 } },
      { name: "statue sombre tournée", photo: { x: 263, y: 461, width: 70, height: 50, angle: -2.1, magnification: 2.4, brightness: 0.76 } },
      { name: "pierre en bord et en perspective", photo: { x: 43, y: 263, width: 64, height: 63, angle: 0.69, magnification: 2.45, perspective: 0.11 } },
      { name: "ciel très peu distinctif", abstain: true, photo: { x: 788, y: 52, width: 52, height: 32, angle: -0.8, magnification: 2.7 } },
    ],
  },
  {
    name: "gros-plan",
    reference: berlin2,
    samples: [
      { name: "inscription dorée inclinée", photo: { x: 271, y: 438, width: 56, height: 32, angle: 1.16, magnification: 3.2 } },
      { name: "détail turquoise de 38 px", photo: { x: 101, y: 216, width: 38, height: 28, angle: -1.6, magnification: 3.6, brightness: 1.1 } },
      { name: "dôme en perspective", photo: { x: 804, y: 131, width: 108, height: 72, angle: -0.9, magnification: 1.65, perspective: 0.16, brightness: 1.04 } },
      { name: "statue absente de ce cadrage", source: berlin1, abstain: true, photo: { x: 263, y: 461, width: 67, height: 60, angle: -0.69, magnification: 2.4, brightness: 0.85 } },
    ],
  },
];
