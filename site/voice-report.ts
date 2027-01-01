import assert from "node:assert/strict";
import { both, four, maximum, voices } from "./voices";

async function holderRows(outside: { key: string; name: string }[], study: "holder" | "quoted") {
  const root = `benchmarks/affect/${study}`;
  const primary = study === "holder" ? "fitted" : "roles_cutoffs";
  const report = await Bun.file(`${root}/comparison.json`).json();
  const readings = await Bun.file(`${root}/readings.json`).json();
  const names = new Map([
    ["maximum", maximum], ["binary", "Yes or no"], ["roles", "Four choices"],
    ["binary_cutoffs", "Yes or no, cutoffs"], ["roles_cutoffs", "Four choices, cutoffs"],
    ["sum", "Equal weights"], ["binary_fit", "Yes or no, fitted"],
    ["roles_fit", "Four choices, fitted"], ["fitted", "Both questions, fitted"],
  ]);
  assert.equal(Bun.SHA256.hash(await Bun.file(`data/affect/${study}.tsv`).bytes(), "hex"), report.source.writing);
  assert.equal(Bun.SHA256.hash(await Bun.file(`${root}/answers/local.json`).bytes(), "hex"), report.local);
  for (const { key, name } of outside) {
    if (!(key in report.outside)) continue;
    const hashes = await Promise.all([1, 2, 3, 4].map(async n =>
      Bun.SHA256.hash(await Bun.file(`${root}/answers/${key}/${n}.txt`).bytes(), "hex")));
    assert.deepEqual(hashes, report.outside[key]);
    names.set(key, name);
  }
  assert.deepEqual(Object.keys(report.results).sort(), [...names.keys()].sort());
  assert.deepEqual(Object.keys(readings).sort(), [...names.keys()].sort());
  return [...names].map(([key, name]) => {
    const answers: unknown = readings[key];
    assert(Array.isArray(answers) && answers.length === 160 && answers.every(n => n === 0 || n === 1));
    const right = answers.map((n, i) => n === Number(i % 4 >= 2));
    const complete = right.filter((_, i) => i % 4 === 0 && right.slice(i, i + 4).every(Boolean)).length;
    const flips = answers.filter((n, i) => i % 2 === 0 && n !== answers[i + 1]).length;
    const correct = right.filter(Boolean).length;
    const extra = right.filter((hit, i) => i % 4 === 1 && !hit).length;
    const missed = right.filter((hit, i) => i % 4 === 3 && !hit).length;
    const stats = report.results[key];
    const counts = [complete, correct, extra, missed, flips];
    assert.deepEqual(counts, [stats.complete, stats.correct, stats.other_errors, stats.both_errors, stats.unstable]);
    const html = `<tr${key === primary ? ' class="local"' : ""}><th scope="row">${name}</th>`
      + counts.map(n => `<td>${n}</td>`).join("") + "</tr>";
    return { name, complete, correct, html };
  }).sort((a, b) => b.complete - a.complete || b.correct - a.correct || a.name.localeCompare(b.name, "en"))
    .map(r => r.html).join("");
}

function feelingRow(name: string, primary: boolean, stats: { macro: number; exact: number; pairs: number; extra: number; missed: number }) {
  const f1 = stats.macro;
  assert(Number.isFinite(f1) && f1 >= 0 && f1 <= 1);
  const html = `<tr${primary ? ' class="local"' : ""}><th scope="row">${name}</th>`
    + `<td>${(100 * f1).toFixed(2)}</td><td>${stats.exact}</td><td>${stats.pairs}</td>`
    + `<td>${stats.extra}</td><td>${stats.missed}</td></tr>`;
  return { name, f1, html };
}

async function practicalRows(outside: { key: string; name: string }[]) {
  const root = "benchmarks/affect/roles";
  const report = await Bun.file(`${root}/comparison.json`).json();
  const second = await Bun.file(`${root}/direction/comparison.json`).json();
  assert.equal(Bun.SHA256.hash(await Bun.file(`${root}/comparison.json`).bytes(), "hex"), second.source.previous);
  assert.equal(Bun.SHA256.hash(await Bun.file(`${root}/direction/decisions.json`).bytes(), "hex"), second.source.decisions);
  assert.equal(Bun.SHA256.hash(await Bun.file("data/affect/roles.tsv").bytes(), "hex"), report.source.writing);
  assert.equal(Bun.SHA256.hash(await Bun.file(`${root}/answers/local.json`).bytes(), "hex"), report.local);
  const names = new Map([
    ["maximum", maximum], ["noisy_or", "Combined scores"], ["binary", "Yes or no"], ["roles", "Four choices"],
    ["binary_cutoffs", "Yes or no, cutoffs"], ["roles_cutoffs", "Four choices, cutoffs"],
    ["binary_fit", "Yes or no, fitted"], ["pooled_fit", "Four choices, pooled fit"],
    ["separate", "Four choices, separate roles"], ["margins", "Both questions, two margins"],
    ["logistic", "Both questions, separate roles"], ["ridge", "Ridge, two margins"],
    ["difference", "Ridge, differences"], ["mean", "Ridge, margins and means"],
    ["candidate", "Ridge, margins and differences"],
  ]);
  for (const { key, name } of outside) {
    if (!(key in report.outside)) continue;
    const hashes = await Promise.all([1, 2].map(async n =>
      Bun.SHA256.hash(await Bun.file(`${root}/answers/${key}/${n}.txt`).bytes(), "hex")));
    assert.deepEqual(hashes, report.outside[key]);
    names.set(key, name);
  }
  assert.deepEqual(Object.keys(second.results).sort(), [...names.keys()].sort());
  for (const key of Object.keys(report.results)) {
    const { first_extra, ...stats } = report.results[key];
    assert.deepEqual(stats, second.results[key === "candidate" ? "logistic" : key]);
  }
  return [...names].map(([key, name]) => feelingRow(name, key === "logistic", second.results[key]))
    .sort((a, b) => b.f1 - a.f1 || a.name.localeCompare(b.name, "en")).map(r => r.html).join("");
}

export async function voiceReport(outside: { key: string; name: string }[], study: "voices" | "sharing") {
  const sharing = study === "sharing";
  const root = `benchmarks/affect/${study}`;
  const report = await Bun.file(`${root}/comparison.json`).json();
  const readings = await Bun.file(`${root}/readings.json`).json();
  const writing = await Bun.file(`data/affect/${study}.tsv`).text();
  assert.equal(Bun.SHA256.hash(writing, "hex"), report.source.writing);
  assert.equal(Bun.SHA256.hash(await Bun.file(`${root}/answers/local.json`).bytes(), "hex"), report.local);
  const messages = writing.trimEnd().split("\n").slice(1).map(line => line.split("\t"));
  const names = new Map<string, string>(sharing ? [
    ["binary", both], ["binary_fit", "Local 9B, both orders with cutoffs"], ["maximum", maximum],
    ["noisy_or", "Local 9B, combined scores"], ["first", "Local 9B, writer first"],
    ["reverse", "Local 9B, neither first"], ["roles", "Local 9B, four choices"], ["candidate", four],
  ] : [
    ["maximum", maximum], ["direct", "Local 9B, direct label"], ["mean", "Local 9B, mean"],
    ["noisy_or", "Local 9B, combined scores"], ["first", "Local 9B, yes first"],
    ["reverse", "Local 9B, no first"], ["question", both],
  ]);
  const missing = sharing ? Object.keys(report.missing) : report.missing;
  for (const { key, name } of outside) {
    if (missing.includes(key)) continue;
    const hashes = await Promise.all([1, 2].map(async n =>
      Bun.SHA256.hash(await Bun.file(`${root}/answers/${key}/${n}.txt`).bytes(), "hex")));
    assert.deepEqual(hashes, report.outside[key]);
    names.set(key, name);
  }
  assert.deepEqual(Object.keys(readings).sort(), [...names.keys()].sort());
  assert.deepEqual(Object.keys(report.results).sort(), [...names.keys()].sort());
  const data = { messages, ...(sharing && { schedule: report.schedule }),
    readers: [...names].map(([key, name]) => ({ name, decisions: readings[key] })) };
  const examples = voices(data, study);
  const rows = [...names].map(([key, name]) => {
    const stats = report.results[key];
    const choices = examples.answers.get(name);
    const hits = examples.pairs.map(pair => pair.readings.map(r => (choices ? choices[r.index] : r.pick) === r.intended));
    assert.equal(hits.flat().filter(Boolean).length, stats.exact);
    assert.equal(hits.filter(pair => pair.every(Boolean)).length, stats.pairs);
    if (sharing) for (const change of ["S", "M", "T"]) {
      const solved = hits.filter((pair, i) => examples.pairs[i].change === change && pair.every(Boolean));
      assert.equal(solved.length, stats.changes[change].pairs);
    }
    assert.equal(readings[key].filter((x: unknown) => x === null).length, stats.invalid);
    return feelingRow(name, !choices, stats);
  }).sort((a, b) => b.f1 - a.f1 || a.name.localeCompare(b.name, "en"));
  const { maximum: original, question, noisy_or, binary, candidate } = report.results;
  const table = rows.map(r => r.html).join("");
  const fields = new Map<string, string>(sharing ? [
    ["holderRows", await holderRows(outside, "holder")], ["quotedRows", await holderRows(outside, "quoted")],
    ["practicalRows", await practicalRows(outside)],
    ["sharingRows", table], ["sharingBoth", String(binary.pairs)], ["sharingFour", String(candidate.pairs)],
    ["sharingScore", (100 * candidate.macro).toFixed(2)], ["sharingBefore", (100 * binary.macro).toFixed(2)],
    ["sharedBoth", String(binary.changes.S.caught)], ["sharedFour", String(candidate.changes.S.caught)],
  ] : [
    ["voiceRows", table], ["voiceMaximum", String(original.pairs)],
    ["voiceBoth", String(question.pairs)], ["voiceCombined", String(noisy_or.pairs)],
    ["voiceScore", (100 * question.macro).toFixed(2)], ["voiceBefore", (100 * original.macro).toFixed(2)],
  ]);
  return { data, examples, fields };
}
