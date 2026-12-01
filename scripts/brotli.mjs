import { createReadStream, createWriteStream } from "node:fs";
import { rename, rm } from "node:fs/promises";
import { pipeline } from "node:stream/promises";
import { constants, createBrotliCompress } from "node:zlib";

export async function precompress(path) {
  const temporary = `${path}.${process.pid}.br.part`;
  try {
    await pipeline(createReadStream(path), createBrotliCompress({ params: { [constants.BROTLI_PARAM_QUALITY]: 4 } }),
      createWriteStream(temporary, { flags: "wx" }));
    await rename(temporary, `${path}.br`);
  } finally {
    await rm(temporary, { force: true });
  }
}
