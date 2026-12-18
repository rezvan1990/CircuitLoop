// Smoke-test the embedded dashboard script, bilingual toggle, and CSV conservation in Node 22+.
const fs = require("node:fs");
const assert = require("node:assert/strict");

const html = fs.readFileSync("docs/index.html", "utf8");
const elements = {};
const document = {
  documentElement: { lang: "en" },
  getElementById(id) {
    return (elements[id] ??= {
      innerHTML: "",
      textContent: "",
      className: "",
      value: "",
      onchange: null,
      onclick: null
    });
  },
  createElement() {
    return { click() {} };
  }
};

const scriptBody = html.split("<script>")[1].split("</script>")[0];
const run = new Function("document", scriptBody + "\nreturn { data, getCSV: () => csv };");
const app = run(document);

for (const r of app.data.radii) {
  for (const s of app.data.scales) {
    elements.radius.value = String(r);
    elements.scale.value = String(s);
    elements.radius.onchange();
    const rows = app.getCSV().split("\n").slice(1);
    assert.equal(rows.length, 6);
    for (const row of rows) {
      const [, total, a, b, c, ext, km, pct] = row.split(",").map(Number);
      assert.ok(Math.abs(total - a - b - c - ext) < 1e-6, "Mass conservation violated");
      assert.equal(km, r);
      assert.equal(pct, s);
    }
  }
}

// Verify French language toggle
elements["btn-fr"].onclick();
assert.equal(document.documentElement.lang, "fr");
assert.ok(elements.title.textContent.includes("rebuts"));
elements["btn-en"].onclick();
assert.equal(document.documentElement.lang, "en");

assert.ok(elements.chart.innerHTML.includes("polyline"));
assert.ok(elements.network.innerHTML.includes("circle"));
assert.ok(elements.matrix.innerHTML.includes("data-r"));
console.log("All 25 dashboard scenarios + EN/FR toggle + SVG network passed");
