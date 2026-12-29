import { $ } from "bun";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { cp, mkdir } from "node:fs/promises";
import { renderToString } from "@tschk/moonshine-dom/ssr";
import { chart, detail, example, initial, results } from "./readings";

const crepus = process.env.CREPUS ?? "crepus";
const version = (await $`${crepus} --version`.text()).trim();
assert.equal(version, "crepus 0.16.5", "Set CREPUS to the 0.16.5 binary");
for (const view of ["chart", "examples"]) {
  for (const target of ["moonshine-ssr", "moonshine-dom"]) {
    await $`${crepus} web build --site site --entry ${view}.crepus --emit ${target} --out-dir .cache/${view}`;
  }
}
const { default: Chart } = await import("../.cache/chart/CrepusEmit.moonshine-ssr");
const { default: Examples } = await import("../.cache/examples/CrepusEmit.moonshine-ssr");

const out = "dist";
const readings = Bun.file("benchmarks/readings.json");
const summary = Bun.file("benchmarks/test.json");
const selection = await Bun.file("benchmarks/selection.json").json();
const recipe = selection.finalists[selection.selected];
const fits = [...recipe.fits, ...selection.selected_stability];
const selected = fits[0];
assert.equal(selected.seed, selection.package_seed);
async function trial(name: string) {
  const result = await Bun.file(`benchmarks/${name}.json`).json();
  const corpus = await Bun.file(`data/${name}.tsv`).bytes();
  assert.equal(result.split, name);
  assert.equal(result.split_sha256, new Bun.CryptoHasher("sha256").update(corpus).digest("hex"));
  assert.equal(result.reader.sha256, selected.reader_sha256);
  assert.equal(result.reference.sha256, selection.reference[0].reader_sha256);
  return result;
}

const { reader, reference, split, split_sha256, comparison } = await trial("test");
const repeats: number[] = [];
for (const [i, fit] of fits.entries()) {
  const result = i ? await Bun.file(`benchmarks/seeds/${fit.seed}.json`).json() : await summary.json();
  assert.equal(result.split_sha256, split_sha256);
  assert.equal(result.reader.sha256, fit.reader_sha256);
  assert.equal(selection.reference[i].seed, fit.seed);
  assert.equal(result.reference.sha256, selection.reference[i].reader_sha256);
  repeats.push(result.reader.correct - result.reference.correct);
}
const data = await readings.json();
const report = results(data);
assert.equal(data.split_sha256, split_sha256);
assert.equal(data.reader_sha256, reader.sha256);
assert.equal(data.reference_sha256, reference.sha256);
assert.equal(report.total, reader.rows);
assert.equal(report.pairs.length, reader.switch_pairs);
assert.equal(report.bars.length, 11);
assert.equal(report.alone.correct, reader.without_context.correct);
assert.equal(report.alone.undecided, reader.without_context.unknown);
assert.equal(report.alone.falseLiteral, reader.without_context.false_literal);
for (const [predictions, expected] of [[report.full, reader], [report.control, reference]]) {
  assert.equal(predictions.correct, expected.correct);
  assert.equal(predictions.undecided, expected.unknown);
  assert.equal(predictions.solved, expected.switch_both);
  assert.equal(predictions.falseLiteral, expected.false_literal);
}
for (const bar of report.bars) {
  const expected = reader.by_label[bar.name.toLowerCase()];
  assert.equal(bar.right, expected.correct);
  assert.equal(bar.rows, expected.rows);
  assert.equal(bar.control, reference.by_label[bar.name.toLowerCase()].correct);
}

function fraction(right: number, total: number) {
  assert(Number.isInteger(right) && Number.isInteger(total) && right >= 0 && right <= total && total > 0);
  return `${right} of ${total}`;
}

const challenges = [];
const stress = await trial("stress");
for (const [name, test] of [
  ["Swapped replies and offers", stress],
  ["Playful promises and polite refusals", await trial("spoken")],
  ["Standalone notes", await trial("dictated")],
  ["Unpunctuated dialogue", await trial("casual")],
] as const) {
  const cells = [test.reader, test.reference].map(result => {
    let correct = 0, turns = 0, complete = 0, scenarios = 0;
    for (const key of Object.keys(result.by_source)) {
      const source = result.by_source[key];
      correct += source.correct;
      turns += source.rows;
      complete += source.complete;
      scenarios += source.scenarios;
    }
    assert.equal(correct, result.correct);
    assert.equal(turns, result.rows);
    return `<td><span>${fraction(correct, turns)}</span><small>${fraction(complete, scenarios)}</small></td>`;
  });
  challenges.push(`<tr><th scope="row">${name}</th>${cells.join("")}</tr>`);
}
const studies = await Bun.file("benchmarks/transfer.json").json();
const controls = await Bun.file("benchmarks/transfer-mean.json").json();
assert.equal(studies.sha256, reader.sha256);
assert.equal(controls.sha256, reference.sha256);
const studyRows = [
  ["Irony and sincerity", "turcan_A", "turcan_E", "ironic_criticism", "ironic_praise", "many", "rated_irony"],
  ["Indirect and direct answers", "refusals"],
  ["Idioms and literal uses", "idioms"],
  ["Metaphors and literal statements", "nominal_metaphors"],
  ["Jokes and picture descriptions", "caption_description"],
  ["Humorous and direct responses", "confrontations"],
].map(([name, ...keys]) => {
  let total = 0, full = 0, simple = 0;
  for (const key of keys) {
    assert.equal(studies[key].pairs, controls[key].pairs);
    total += studies[key].pairs;
    full += studies[key].both;
    simple += controls[key].both;
  }
  return `<tr><th scope="row">${name}</th><td>${fraction(full, total)}</td><td>${fraction(simple, total)}</td></tr>`;
});

const graph = chart(report);
const scores = [
  ["Socialite", report.full], ["Reply alone", report.alone], ["Simpler model", report.control],
] as const;
const { gained, lost, paired_95_pp } = reader.context_effect;
// Keep the live report linked to the code and data it was built from.
const revision = existsSync(".git") ? (await $`git rev-parse HEAD`.text()).trim() : "main";
const fields = new Map<string, string>([
  ["revision", revision],
  ["trainingRows", selected.train_rows.toLocaleString("en-US")],
  ["strippedRows", selected.masked_rows.toLocaleString("en-US")],
  ["size", (recipe.graph_bytes / 1024 ** 2).toFixed(1)],
  ["total", report.total.toLocaleString("en-US")], ["notes", String(report.notes)],
  ["dialogue", String(reader.dialogue.rows)], ["rightNotes", String(reader.notes.correct)],
  ["withLine", String(reader.dialogue.correct)], ["withoutLine", String(reader.dialogue_without_context.correct)],
  ["complete", String(stress.reader.crossed_all_four)], ["crossed", String(stress.reader.crossed_scenarios)],
  ["controlComplete", fraction(stress.reference.crossed_all_four, stress.reference.crossed_scenarios)],
  ["challenges", challenges.join("")], ["studies", studyRows.join("")],
  ["captions", fraction(studies.caption_description.positive, studies.caption_description.pairs)],
  ["playful", String(studies.caption_description.joke_or_sarcasm)],
  ["invariants", fraction(reader.invariant_both, reader.invariant_pairs)],
  ["headChoices", String(reader.head_top1)], ["teacherChoices", String(reader.qwen_top1)],
  ["headWithTone", String(reader.head_with_tone_top1)], ["teacherWithTone", String(reader.qwen_with_tone_top1)],
  ["full", graph.total], ["alone", graph.alone], ["control", graph.control],
  ["pairs", String(report.pairs.length)], ["solved", String(report.full.solved)],
  ["controlSolved", fraction(report.control.solved, report.pairs.length)],
  ["masked", String(reader.masked_reply_switch_both)], ["needed", String(reader.solved_only_with_reply)],
  ["gained", String(gained)], ["lost", String(lost)], ["fromAbstention", String(report.fromAbstention)],
  ["answered", String(report.answered)], ["rightWith", String(report.rightWith)],
  ["rightWithout", String(report.rightWithout)], ["interval", paired_95_pp.join(" to ")],
  ["repeatWins", fraction(repeats.filter(n => n > 0).length, repeats.length)],
  ["minGap", String(Math.min(...repeats))], ["maxGap", String(Math.max(...repeats))],
  ["againstMean", comparison.paired_95_pp.join(" to ")],
  ["chart", renderToString(() => Chart({
    scope: { ...graph, compare: true, baseline: "alone", detail: detail(graph.bars[0], "alone") },
  }))],
  ["examples", renderToString(() => Examples({ scope: example(report.pairs, initial) }))],
  ["scores", scores.map(([name, row]) => `<tr><th scope="row">${name}</th><td>${row.correct}</td>`
    + `<td>${row.solved}</td><td>${row.undecided}</td><td>${row.falseLiteral}</td></tr>`).join("")],
]);
const page = (await Bun.file("site/index.html").text()).replace(/\{\{(\w+)\}\}/g, (_, name) => {
  const value = fields.get(name);
  assert(value && value !== "undefined", `Missing benchmark value: ${name}`);
  return value;
});
// Put measured lengths in the stylesheet so the page needs no inline styles or scripts.
const sizes = graph.bars.map((b, i) =>
  `.column:nth-child(${i + 1}){--full:${b.fullLabel};--alone:${b.aloneLabel};--control:${b.controlLabel}}`).join("\n");
const bundle = await Bun.build({ entrypoints: ["site/report.ts"], target: "browser", minify: true });
if (!bundle.success) throw new AggregateError(bundle.logs, "Could not bundle Moonshine");
await mkdir(out, { recursive: true });
await Bun.write(`${out}/index.html`, page);
await Bun.write(`${out}/style.css`, `${await Bun.file("site/style.css").text()}\n${sizes}\n`);
await Bun.write(`${out}/report.js`, bundle.outputs[0]);
await Bun.write(`${out}/readings.json`, readings);
await Bun.write(`${out}/results.json`, summary);
await Bun.write(`${out}/moonshine-LICENSE.txt`, Bun.file("node_modules/@tschk/moonshine-dom/LICENSE"));
for (const asset of ["_headers", "mark.svg", "fonts"]) await cp(`site/${asset}`, `${out}/${asset}`, { recursive: true });
await cp("benchmarks/benchmark.png", `${out}/benchmark.png`);
console.log(`${version} + Moonshine: ${report.total} ${split} rows, ${report.pairs.length} pairs → ${out}`);
