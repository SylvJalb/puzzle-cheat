import assert from "node:assert/strict";
import { test } from "node:test";
import { localeCookie, resolveLocale } from "../../src/i18n/locale";

test("le choix explicite prime sur les langues du navigateur", () => {
  assert.equal(resolveLocale("other=foo; piecespot_locale=fr", ["es-MX", "en-US"]), "fr");
});

test("les variantes régionales sont reconnues dans l’ordre des préférences", () => {
  assert.equal(resolveLocale("piecespot_locale=de", ["de-DE", "es-MX", "fr-CA"]), "es");
  assert.equal(resolveLocale("", ["fr-CA", "es-MX"]), "fr");
  assert.equal(resolveLocale("", [], "fr-CA"), "fr");
});

test("l’anglais est la langue de repli", () => {
  assert.equal(resolveLocale("", ["de-DE"]), "en");
  assert.equal(resolveLocale("piecespot_locale=__proto__"), "en");
  assert.equal(resolveLocale("other_piecespot_locale=fr", ["ja-JP"]), "en");
});

test("le cookie dure un an et reçoit l’attribut Secure sous HTTPS", () => {
  const expected = "piecespot_locale=es; Path=/; Max-Age=31536000; SameSite=Lax";
  assert.equal(localeCookie("es", false), expected);
  assert.equal(localeCookie("es", true), `${expected}; Secure`);
});
