import assert from "node:assert/strict";
import { voices } from "./voices";

export async function voiceReport(outside: { key: string; name: string }[]) {
  const root = "benchmarks/affect/voices";
  const report = await Bun.file(`${root}/comparison.json`).json();
  const readings = await Bun.file(`${root}/readings.json`).json();
  const writing = await Bun.file("data/affect/voices.tsv").text();
  assert.equal(Bun.SHA256.hash(writing, "hex"), report.source.writing);
  assert.equal(Bun.SHA256.hash(await Bun.file(`${root}/answers/local.json`).bytes(), "hex"), report.local);
  const messages = writing.trimEnd().split("\n").slice(1).map(line => line.split("\t"));
  const names = new Map([
    ["maximum", "Local 9B, maximum"], ["direct", "Local 9B, direct label"], ["mean", "Local 9B, mean"],
    ["noisy_or", "Local 9B, combined scores"], ["first", "Local 9B, yes first"],
    ["reverse", "Local 9B, no first"], ["question", "Local 9B, both orders"],
  ]);
  for (const { key, name } of outside) {
    if (report.missing.includes(key)) continue;
    const hashes = await Promise.all([1, 2].map(async n =>
      Bun.SHA256.hash(await Bun.file(`${root}/answers/${key}/${n}.txt`).bytes(), "hex")));
    assert.deepEqual(hashes, report.outside[key]);
    names.set(key, name);
  }
  assert.deepEqual(Object.keys(readings).sort(), [...names.keys()].sort());
  assert.deepEqual(Object.keys(report.results).sort(), [...names.keys()].sort());
  const data = { messages, readers: [...names].map(([key, name]) => ({ name, decisions: readings[key] })) };
  const examples = voices(data);
  const rows = [...names].map(([key, name]) => {
    const stats = report.results[key];
    const choices = examples.answers.get(name);
    const hits = examples.pairs.map(pair => pair.readings.map(r => (choices ? choices[r.index] : r.pick) === r.intended));
    assert.equal(hits.flat().filter(Boolean).length, stats.exact);
    assert.equal(hits.filter(pair => pair.every(Boolean)).length, stats.pairs);
    assert.equal(readings[key].filter((x: unknown) => x === null).length, stats.invalid);
    const f1 = stats.macro;
    assert(Number.isFinite(f1) && f1 >= 0 && f1 <= 1);
    const html = `<tr${key === "question" ? ' class="local"' : ""}><th scope="row">${name}</th>`
      + `<td>${(100 * f1).toFixed(2)}</td><td>${stats.exact}</td><td>${stats.pairs}</td>`
      + `<td>${stats.extra}</td><td>${stats.missed}</td></tr>`;
    return { name, f1, html };
  }).sort((a, b) => b.f1 - a.f1 || a.name.localeCompare(b.name, "en"));
  const { maximum, question, noisy_or } = report.results;
  const fields = new Map([
    ["voiceRows", rows.map(r => r.html).join("")], ["voiceMaximum", String(maximum.pairs)],
    ["voiceBoth", String(question.pairs)], ["voiceCombined", String(noisy_or.pairs)],
    ["voiceScore", (100 * question.macro).toFixed(2)], ["voiceBefore", (100 * maximum.macro).toFixed(2)],
  ]);
  return { data, examples, fields };
}
