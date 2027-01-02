import { $ } from "bun";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { cp, mkdir } from "node:fs/promises";
import { renderToString } from "@tschk/moonshine-dom/ssr";
import { additionalReaders, calls, conversation, firstCall } from "./calls";
import { choices as parseChoices, choiceView } from "./choices";
import { causeReport, emotionReport, exchangeReport, focusReport, preferenceReport, requirementReport,
  sceneReport, speakerReport, stakesReport } from "./emotion-report";
import { emotionView, reactionView } from "./emotions";
import { chart, detail, example, initial, rate, results } from "./readings";
import { requirementView } from "./requirements";
import { passages, passageView } from "./signals";
import { stakesView } from "./stakes";
import { lineReport, voiceReport } from "./voice-report";
import { voiceView } from "./voices";

const crepus = process.env.CREPUS ?? "crepus";
const version = (await $`${crepus} --version`.text()).trim();
assert.equal(version, "crepus 0.16.5", "Set CREPUS to the 0.16.5 binary");
for (const view of ["chart", "examples", "call", "passages", "emotions", "focus", "stakes", "requirements", "choices", "voices"]) {
  for (const target of ["moonshine-ssr", "moonshine-dom"]) {
    await $`${crepus} web build --site site --entry ${view}.crepus --emit ${target} --out-dir .cache/${view}`;
  }
}
const { default: Chart } = await import("../.cache/chart/CrepusEmit.moonshine-ssr");
const { default: Choices } = await import("../.cache/choices/CrepusEmit.moonshine-ssr");
const { default: Emotions } = await import("../.cache/emotions/CrepusEmit.moonshine-ssr");
const { default: Examples } = await import("../.cache/examples/CrepusEmit.moonshine-ssr");
const { default: Focus } = await import("../.cache/focus/CrepusEmit.moonshine-ssr");
const { default: Call } = await import("../.cache/call/CrepusEmit.moonshine-ssr");
const { default: Passages } = await import("../.cache/passages/CrepusEmit.moonshine-ssr");
const { default: Requirements } = await import("../.cache/requirements/CrepusEmit.moonshine-ssr");
const { default: Stakes } = await import("../.cache/stakes/CrepusEmit.moonshine-ssr");
const { default: Voices } = await import("../.cache/voices/CrepusEmit.moonshine-ssr");

const out = "dist";
const folder = "benchmarks/contrast";
const readings = Bun.file(`${folder}/readings.json`);
const summary = Bun.file(`${folder}/panel.json`);
const selection = await Bun.file(`${folder}/selection.json`).json();
const followup = "benchmarks/replication";
const current = await Bun.file(`${followup}/selection.json`).json();
const grounded = await Bun.file(`${followup}/grounded/selection.json`).json();
const timing = await Bun.file(`${followup}/timing.json`).json();
const original = await Bun.file("benchmarks/selection.json").json();
const v1 = original.finalists[original.selected].fits[0].reader_sha256;
const simple = original.reference[0].reader_sha256;
const selected = selection.fits[0];
assert.equal(selected.seed, 42);
assert.equal(current.fits[0].seed, 42);
assert.deepEqual(current.recipe.intent, selection.recipe.intent);
assert.deepEqual(current.state_sha256.intent, selection.state_sha256.intent);
assert.deepEqual(grounded.recipe.intent, selection.recipe.intent);
assert.deepEqual(grounded.state_sha256.intent, selection.state_sha256.intent);
assert.equal(grounded.fits[0].reader_sha256, new Bun.CryptoHasher("sha256").update(await Bun.file(`${followup}/grounded/seeds/42.npz`).bytes()).digest("hex"));
assert.equal(current.fits[0].reader_sha256, new Bun.CryptoHasher("sha256").update(await Bun.file("socialite/context.npz").bytes()).digest("hex"));
assert.equal(current.judge.sha256, new Bun.CryptoHasher("sha256").update(await Bun.file(`${followup}/seeds/judge-42.npz`).bytes()).digest("hex"));
async function checkAnswers(path: string, run: { sha256: string; decisions: string }) {
  const answers = await Bun.file(path).text();
  assert.equal(run.sha256, new Bun.CryptoHasher("sha256").update(answers).digest("hex"));
  const decisions = answers.trim().split("\n").sort().map((line, index) => {
    assert.equal(line.slice(0, 4), `${String(index + 1).padStart(3, "0")} `);
    return line.slice(4);
  });
  assert.equal(run.decisions, decisions.join(""));
}

async function trial(name: string, round?: "contrast" | "replication") {
  const root = !round ? folder : round === "replication" ? followup : `${followup}/regression`;
  const result = await Bun.file(`${root}/${name}.json`).json();
  const split = round ? `${round}/${name}` : ["panel", "confirmation_dev"].includes(name) ? `contrast/${name}` : name;
  const corpus = await Bun.file(`data/${split}.tsv`).bytes();
  assert.equal(result.split, split);
  assert.equal(result.split_sha256, new Bun.CryptoHasher("sha256").update(corpus).digest("hex"));
  if (round) {
    for (const [prefix, record] of [["socialite", current], ["grounded", grounded]]) {
      assert.equal(record.fits.length, 5);
      for (const [i, fit] of record.fits.entries()) {
        assert.equal(fit.seed, 42 + i);
        const run = result.models[`${prefix}/${i ? `seed-${fit.seed}` : "full"}`];
        assert.equal(run.sha256, fit.reader_sha256);
      }
    }
    assert.equal(result.models["first-9b/full"].sha256, selected.reader_sha256);
    assert.equal(result.models["judge/native"].revision, current.revision);
    assert.equal(result.models["judge/fitted"].sha256, current.judge.sha256);
    assert.equal(result.models["reader/full"].sha256, v1);
    assert.equal(result.models["mean/full"].sha256, simple);
    const answersRoot = round === "replication" ? `${followup}/answers` : `${folder}/answers/${name}`;
    for (const key of Object.keys(result.models)) {
      if (key.includes("/")) continue;
      await checkAnswers(`${answersRoot}/${key}.txt`, result.models[key]);
    }
  } else {
    assert.equal(result.reader.sha256, selected.reader_sha256);
    assert.equal(result.original.sha256, v1);
    assert.equal(result.reference.sha256, simple);
  }
  return result;
}

const { reader, reference, original: prior, split, split_sha256, comparison, vs_original } = await trial("panel");
const confirmation = await trial("confirmation_dev");
const repeats: number[] = [];
for (const [i, fit] of selection.fits.entries()) {
  const result = i ? await Bun.file(`${folder}/seeds/${fit.seed}.json`).json() : await summary.json();
  assert.equal(fit.seed, 42 + i);
  assert.equal(result.split_sha256, split_sha256);
  assert.equal(result.reader.sha256, fit.reader_sha256);
  repeats.push(result.reader.correct - reference.correct);
}
assert.equal(repeats.length, 5);
const data = await readings.json();
const report = results(data);
assert.equal(data.split_sha256, split_sha256);
assert.equal(data.reader_sha256, reader.sha256);
assert.equal(data.reference_sha256, reference.sha256);
assert.equal(data.original_sha256, prior.sha256);
assert.equal(report.total, reader.rows);
assert.equal(report.pairs.length, reader.switch_pairs);
assert.equal(report.bars.length, 11);
assert.equal(report.alone.correct, reader.without_context.correct);
assert.equal(report.alone.undecided, reader.without_context.unknown);
assert.equal(report.alone.falseLiteral, reader.without_context.false_literal);
for (const [predictions, expected] of [[report.full, reader], [report.control, reference], [report.prior, prior]]) {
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
  assert.equal(bar.prior, prior.by_label[bar.name.toLowerCase()].correct);
}

function fraction(right: number, total: number) {
  assert(Number.isInteger(right) && Number.isInteger(total) && right >= 0 && right <= total && total > 0);
  return `${right} of ${total}`;
}

const challenges = [];
for (const [name, test] of [
  ["Original test", await trial("test")],
  ["Swapped replies and offers", await trial("stress")],
  ["Playful promises and polite refusals", await trial("spoken")],
  ["Standalone notes", await trial("dictated")],
  ["Unpunctuated dialogue", await trial("casual")],
] as const) {
  const cells = [test.reader, test.original, test.reference].map(result => {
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
    return `<td><span>${correct}/${turns}</span><small>${complete}/${scenarios}</small></td>`;
  });
  challenges.push(`<tr><th scope="row">${name}</th>${cells.join("")}</tr>`);
}
const studies = await Bun.file(`${folder}/transfer.json`).json();
const latestStudies = await Bun.file(`${followup}/transfer.json`).json();
const first = await Bun.file(`${folder}/transfer-reader.json`).json();
const controls = await Bun.file(`${folder}/transfer-mean.json`).json();
assert.equal(studies.sha256, reader.sha256);
assert.equal(latestStudies.sha256, current.fits[0].reader_sha256);
assert.equal(first.sha256, prior.sha256);
assert.equal(controls.sha256, reference.sha256);
const irony = ["turcan_A", "turcan_E", "ironic_criticism", "ironic_praise", "many", "rated_irony"];
const ironyPairs = irony.reduce((n, key) => n + studies[key].pairs, 0);
for (const key of irony) assert.deepEqual(studies[key].forced_intent, latestStudies[key].forced_intent);
const binaryIrony = [
  ["Socialite", latestStudies, "forced_call"],
  ["First 9B reader", studies, "forced_call"],
  ["Intent scores", studies, "forced_intent"],
].map(([name, results, source]) => {
  const cells = ["jokes_caught", "serious_correct", "both_correct"].map(field => {
    const correct = irony.reduce((n, key) => n + results[key][source][field], 0);
    return `<td>${correct}/${ironyPairs}</td>`;
  });
  return `<tr><th scope="row">${name}</th>${cells.join("")}</tr>`;
});
const studyRows = [
  ["Irony and sincerity", ...irony],
  ["Indirect and direct answers", "refusals"],
  ["Idioms and literal uses", "idioms"],
  ["Metaphors and literal statements", "nominal_metaphors"],
  ["Jokes and picture descriptions", "caption_description"],
  ["Humorous and direct responses", "confrontations"],
].map(([name, ...keys]) => {
  const total = keys.reduce((n, key) => n + studies[key].pairs, 0);
  const cells = [studies, first, controls].map(result => {
    const both = keys.reduce((n, key) => {
      assert.equal(result[key].pairs, studies[key].pairs);
      return n + result[key].both;
    }, 0);
    return `<td>${both}/${total}</td>`;
  });
  return `<tr><th scope="row">${name}</th>${cells.join("")}</tr>`;
});

function fill(template: string, entries: [string, string][]) {
  const fields = new Map<string, string>();
  for (const [name, value] of entries) {
    assert(!fields.has(name), `Duplicate benchmark value: ${name}`);
    fields.set(name, value);
  }
  return template.replace(/\{\{(\w+)\}\}/g, (_, name) => {
    const value = fields.get(name);
    assert(value && value !== "undefined", `Missing benchmark value: ${name}`);
    return value;
  });
}

// One miss in 133 changes the average slightly more than one miss in 141.
function callScore(average: number) {
  return `${(100 * average).toFixed(2)}%`;
}

// Unlike resampling a perfect run, the Wilson interval still reflects the sample size.
function wilson(correct: number, total: number) {
  const z = 1.959963984540054;
  const center = correct + z * z / 2;
  const margin = z * Math.sqrt(correct * (1 - correct / total) + z * z / 4);
  const lower = correct === 0 ? 0 : (center - margin) / (total + z * z);
  const upper = correct === total ? 1 : (center + margin) / (total + z * z);
  return { bounds: [lower * 100, upper * 100],
    cell: `<td>${correct}/${total}<small>${rate(lower, 1)} to ${rate(upper, 1)}</small></td>` };
}

const csv = ["round,model,balanced_accuracy_pct,playful_caught_pct,serious_correct_pct,playful_caught,playful,serious_correct,serious,pairs_solved,pairs,jokes_missed,jokes,sarcasm_missed,sarcasm,serious_missed,playful_95_low_pct,playful_95_high_pct,serious_95_low_pct,serious_95_high_pct"];
// Keep the live report linked to the code and data it was built from.
const revision = existsSync(".git") ? (await $`git rev-parse HEAD`.text()).trim() : "main";
const template = await Bun.file("site/round.html").text();
const later = await Bun.file("benchmarks/later/scores.json").json();
async function scoreboard(round: "replication" | "contrast") {
  const binary = await trial("calls", round);
  const history = await trial("history", round);
  const replay = later[round];
  const path = round === "replication" ? followup : `${followup}/regression`;
  assert.equal(replay.original, new Bun.CryptoHasher("sha256").update(await Bun.file(`${path}/calls.json`).bytes()).digest("hex"));
  const singles = calls(binary, replay);
  const pairs = calls(history);
  assert.deepEqual([singles.jokes, singles.serious, pairs.groups.length, pairs.paired], [141, 133, 80, true]);
  const replays: string[] = [];
  for (const row of singles.later) {
    const run = replay.models[row.key];
    await checkAnswers(`benchmarks/later/answers/${round}/${row.key}.txt`, run);
    const match = conversation(singles, { ...firstCall(singles), against: row.key });
    assert.equal(match.gains, run.reader_minus_model.gained);
    assert.equal(match.losses, run.reader_minus_model.lost);
    replays.push(`<tr><th scope="row"><a href="#call-controls" data-replay="${row.key}">${row.name.replace(" (replay)", "")}</a></th>`
      + `<td>${callScore(row.average)}</td><td>${match.gains}</td><td>${match.losses}</td></tr>`);
  }
  assert.equal(replays.length + replay.missing.length, singles.fresh ? 5 : 3);
  for (const [test, result] of [[singles, binary], [pairs, history]] as const) {
    for (const model of [test.primary, test.note]) {
      const run = result.models[model.key];
      const confident = model.confidence.flatMap((p, i) => p >= 0.9 ? [i] : []);
      assert.equal(confident.length, run.at_least_90);
      assert.equal(confident.filter(i => model.answers[i] === test.gold[i]).length, run.correct_at_least_90);
    }
  }
  const kinds = ["joke", "sarcasm", "literal"].map(intent =>
    singles.cases.flatMap((row, i) => row.intent === intent ? [i] : []));
  const mistakes: string[] = [];
  const intervals: string[] = [];
  const rows = singles.ranks.map(row => {
    const other = pairs.ranks.find(r => r.key === row.key);
    const missed = kinds.map(indices => indices.filter(i => row.answers[i] !== singles.gold[i]).length);
    assert.equal(missed[0] + missed[1], singles.jokes - row.caught);
    assert.equal(missed[2], singles.serious - row.direct);
    const cells = missed.map((n, i) => `<td>${n}/${kinds[i].length}</td>`);
    mistakes.push(`<tr><th scope="row">${row.name}</th>${cells.join("")}</tr>`);
    const playful = wilson(row.caught, singles.jokes);
    const serious = wilson(row.direct, singles.serious);
    intervals.push(`<tr><th scope="row">${row.name}</th>${playful.cell}${serious.cell}</tr>`);
    csv.push([round, row.name, 100 * row.average, 100 * row.caught / singles.jokes, 100 * row.direct / singles.serious,
      row.caught, singles.jokes, row.direct, singles.serious, other?.both, other && pairs.groups.length,
      missed[0], kinds[0].length, missed[1], kinds[1].length, missed[2], ...playful.bounds, ...serious.bounds].join(","));
    const meter = `<meter aria-hidden="true" min="0" max="1" value="${row.average}"></meter>`;
    const primary = row.key === singles.primary.key;
    const opponent = primary ? "" : ` data-opponent="${row.key}"`;
    return `<tr${primary ? ' class="local"' : ""}><th scope="row"${opponent}>${row.name}</th>`
      + `<td>${meter}<b>${callScore(row.average)}</b></td><td>${rate(row.caught, singles.jokes)}</td>`
      + `<td>${rate(row.direct, singles.serious)}</td><td>${other ? `${other.both}/80` : "Not run"}</td></tr>`;
  });
  const gaps = (key: string, field: string) => singles.ranks.filter(row => row.key !== key).map(row => {
    const gap = binary.models[row.key][field];
    const paired = history.models[row.key]?.[field];
    const cell = paired ? `${paired.difference_pp}<small>${paired.paired_95_pp.join(" to ")}</small>` : "Not run";
    return `<tr><th scope="row">${row.name}</th><td>${gap.difference_pp}<small>${gap.paired_95_pp.join(" to ")}</small></td>`
      + `<td>${cell}</td></tr>`;
  }).join("");
  const writers = singles.cases.map(row => row.group.split("-")[0]);
  const omissions = [...new Set(writers)].map(writer => {
    const recall = (label: string) => {
      const kept = singles.gold.flatMap((gold, i) => gold === label && writers[i] !== writer ? [i] : []);
      assert(kept.length);
      return kept.filter(i => singles.primary.answers[i] === label).length / kept.length;
    };
    return (recall("J") + recall("S")) / 2;
  });
  assert.equal(omissions.length, 6);
  const outside = singles.ranks.filter(row => !row.key.includes("/"));
  assert.equal(outside.length, singles.fresh ? 7 : 9);
  const leads = outside.map(row => (row.average - singles.primary.average) * 100);
  assert(leads.every(lead => lead > 0), "Revisit the description of the outside leads");
  let outsideRight = 0, outsideWrong = 0;
  for (const [i, target] of singles.gold.entries()) {
    if (outside.some(row => row.answers[i] === singles.primary.answers[i])) continue;
    if (singles.primary.answers[i] === target) outsideWrong++;
    else outsideRight++;
  }
  const html = fill(template, [
    ["revision", revision], ["round", round], ["title", singles.fresh ? "New calls" : "First calls"],
    ["low", callScore(Math.min(...omissions))], ["high", callScore(Math.max(...omissions))],
    ["outside", String(outside.length)], ["minLead", Math.min(...leads).toFixed(2)],
    ["maxLead", Math.max(...leads).toFixed(2)],
    ["missed", String(singles.cases.length - singles.primary.caught - singles.primary.direct)],
    ["outsideRight", String(outsideRight)], ["outsideWrong", String(outsideWrong)],
    ["roundNote", singles.fresh ? "We set these calls aside before changing the reader. Only the local readers took the new pairs test."
      : "We knew the first results when we changed Socialite. This replay checks earlier mistakes, not performance on unseen calls."],
    ["mistakes", mistakes.join("")], ["intervals", intervals.join("")],
    ["replays", replays.join("")],
    ["rankings", rows.join("")], ["gaps", gaps(singles.primary.key, "reader_minus_model")],
    ["noteGaps", gaps(singles.note.key, "grounded_minus_model")], ["caught", String(singles.primary.caught)],
    ["direct", String(singles.primary.direct)], ["average", callScore(singles.primary.average)],
  ]);
  return { binary, history, singles, pairs, html };
}
const { binary, history, singles, pairs, html: freshBoard } = await scoreboard("replication");
const previous = await scoreboard("contrast");
const outsideReaders = previous.singles.ranks.filter(r => !r.key.includes("/"));
const storyReaders = [...outsideReaders, ...additionalReaders];
const [feelings, exchanges, focus, scenes, speakers, stories, causes, preferences, choices, scenarios, voices, sharing, lines] = await Promise.all([
  emotionReport(outsideReaders), exchangeReport(outsideReaders), focusReport(outsideReaders), sceneReport(outsideReaders),
  speakerReport(), stakesReport(storyReaders), causeReport(), preferenceReport(storyReaders, "preferences"),
  preferenceReport(storyReaders, "current"), requirementReport(),
  voiceReport(storyReaders, "voices"), voiceReport(storyReaders, "sharing"), lineReport(storyReaders),
]);
const shifts = ["socialite/full", "grounded/full", "first-9b/full"].map(key => {
  const row = pairs.ranks.find(r => r.key === key);
  assert(row && row.ordered !== undefined && row.ordered >= row.both);
  return `<tr><th scope="row">${row.name}</th><td>${row.ordered}/80</td><td>${row.both}/80</td></tr>`;
});
const swaps = calls(await trial("crossed", "replication"));
assert.deepEqual([swaps.jokes, swaps.serious, swaps.groups.length], [96, 96, 48]);
const swappedRows = swaps.ranks.map(row => `<tr><th scope="row">${row.name}</th>`
  + `<td>${row.caught + row.direct}/192</td><td>${row.both}/96</td><td>${row.complete}/48</td><td>${row.constant}/48</td></tr>`);
const combined = "benchmarks/fusion";
const combinedHash = new Bun.CryptoHasher("sha256").update(await Bun.file(`${combined}/seeds/42.npz`).bytes()).digest("hex");
const [combinedFirst, combinedSecond] = await Promise.all([previous.binary, binary].map(async round => {
  const replay = await Bun.file(`${combined}/regression/${round.split.split("/")[0]}.json`).json();
  assert.equal(replay.split_sha256, round.split_sha256);
  assert.deepEqual(replay.cases, round.cases);
  assert.equal(replay.models["combined/full"].sha256, combinedHash);
  assert.deepEqual(replay.models["socialite/full"].decisions, round.models["socialite/full"].decisions);
  return callScore(replay.models["combined/full"].balanced);
}));
const reserved = [["calls", 240, 1], ["history", 64, 2], ["crossed", 40, 4]] as const;
const localTests = await Promise.all(reserved.map(async ([name, total, width]) => {
  const result = await Bun.file(`${combined}/${name}.json`).json();
  const data = await Bun.file(`data/fusion/${name}.tsv`).bytes();
  assert.equal(result.split_sha256, new Bun.CryptoHasher("sha256").update(data).digest("hex"));
  assert.equal(result.primary, "combined/full");
  assert.equal(result.models[result.primary].sha256, combinedHash);
  assert.equal(result.models["socialite/full"].sha256, current.fits[0].reader_sha256);
  assert.equal(result.models["grounded/full"].sha256, grounded.fits[0].reader_sha256);
  assert.equal(result.cases.length, total * width);
  return { total, models: result.models };
}));
const localRows = [["Socialite", "socialite/full"], ["Note alone", "grounded/full"], ["Combined", "combined/full"]]
  .map(([label, key]) => `<tr><th scope="row">${label}</th>`
    + localTests.map(({ total, models }) => `<td>${models[key].complete}/${total}</td>`).join("") + "</tr>");

const [demonstrations, heldOut] = await Promise.all(["dev", "test"].map(async split => {
  const record = await Bun.file(`benchmarks/signals/${split}.json`).json();
  const data = await Bun.file(`data/signals/${split}.tsv`).text();
  assert.equal(record.split_sha256, new Bun.CryptoHasher("sha256").update(data).digest("hex"));
  assert.equal(record.revision, current.revision);
  assert.deepEqual(record.upstream_sha256, current.upstream_sha256);
  const rows = passages(data.trimEnd().split("\n").slice(1).map(line => {
    const [id, previous, text, expected] = line.split("\t");
    return { id, previous, text, expected, development: split === "dev",
      missed: record.results.misses.includes(id), ...record.answers[id] };
  }));
  assert.equal(rows.length, record.results.passages);
  assert.equal(rows.filter(row => !row.missed).length, record.results.correct);
  return { rows, instructions: record.instructions, scores: record.results, alone: record.without_previous };
}));
assert.equal(demonstrations.instructions, heldOut.instructions);
const music = ["note01", "note02", "note09", "note03", "note04", "note10"];
const signalRows = music.map(id => {
  const sample = demonstrations.rows.find(row => row.id === id);
  assert(sample);
  return sample;
}).concat(heldOut.rows);
const signals = heldOut.scores;
assert.equal(heldOut.rows.filter(row => row.previous).length, 2 * signals.pairs);
assert.equal(heldOut.alone.both_correct, 0);

const followupSignals = await Bun.file("benchmarks/signals/followup/selection.json").json();
assert.equal(followupSignals.selected, null);
const agreements = Object.keys(followupSignals.pairs).map(key => {
  const result = followupSignals.pairs[key].results;
  assert.equal(result.passages, demonstrations.scores.passages);
  assert(result.misses.includes("note01"));
  return result.correct;
});
const bestAgreement = Math.max(...agreements);
assert(bestAgreement < demonstrations.scores.correct);

const initialCall = firstCall(pairs);
assert.equal(timing.split_sha256, binary.split_sha256);
assert.deepEqual(timing.case_numbers, Array.from({ length: 12 }, (_, i) => 1 + 23 * i));
function duration(key: string) {
  const run = timing.models[key];
  assert.equal(run.sha256, binary.models[key].sha256);
  const times: number[] = run.ms_per_call;
  assert.equal(times.length, 5);
  assert(times.every(ms => Number.isFinite(ms) && ms > 0));
  const sorted = times.toSorted((a, b) => a - b);
  assert.equal(run.median_ms, sorted[2]);
  const ms = sorted.map(value => Math.round(value).toLocaleString("en-US"));
  return `${ms[2]} ms (range ${ms[0]} to ${ms[4]} ms)`;
}
function spread(reader: string) {
  const scores = ["full", "seed-43", "seed-44", "seed-45", "seed-46"].map(s => binary.models[`${reader}/${s}`].balanced);
  return `${callScore(Math.min(...scores))} to ${callScore(Math.max(...scores))}`;
}
const before = binary.models["first-9b/full"];
const earlierTurns = binary.models["socialite/last"].reader_minus_model;
const graph = chart(report);
const scores = [
  ["Socialite", report.full], ["Reply alone", report.alone], ["Socialite v1", report.prior], ["Simpler model", report.control],
] as const;
const { gained, lost, paired_95_pp } = reader.context_effect;
const fields: [string, string][] = [
  ...feelings.fields,
  ...exchanges.fields,
  ...focus.fields,
  ...scenes,
  ...speakers,
  ...stories.fields,
  ...causes,
  ...preferences.fields,
  ...choices.fields,
  ...scenarios.fields,
  ...voices.fields,
  ...sharing.fields,
  ...lines.fields,
  ["lineBrowser", renderToString(() => Voices({ scope: voiceView(lines.examples) }))],
  ["voiceBrowser", renderToString(() => Voices({ scope: voiceView(voices.examples) }))],
  ["sharingBrowser", renderToString(() => Voices({ scope: voiceView(sharing.examples) }))],
  ["choiceBrowser", renderToString(() => Choices({ scope: choiceView(parseChoices(choices.data)) }))],
  ["requirementBrowser", renderToString(() => Requirements({ scope: requirementView(scenarios.examples) }))],
  ["stakesBrowser", renderToString(() => Stakes({ scope: stakesView(stories.examples) }))],
  ["focusBrowser", renderToString(() => Focus({ scope: reactionView(focus.examples) }))],
  ["emotionBrowser", renderToString(() => Emotions({ scope: emotionView(feelings.examples) }))],
  ["revision", revision],
  ["size", current.recipe.size],
  ["freshBoard", freshBoard], ["previousBoard", previous.html],
  ["callAverage", callScore(singles.primary.average)], ["bothCalls", String(pairs.primary.both)],
  ["shiftRows", shifts.join("")],
  ["localRows", localRows.join("")],
  ["combinedFirst", combinedFirst], ["combinedSecond", combinedSecond],
  ["combinedInterval", localTests[0].models["socialite/full"].reader_minus_model.paired_95_pp.join(" to ")],
  ["swappedRows", swappedRows.join("")], ["swappedComplete", String(swaps.primary.complete)],
  ["beforeCalls", callScore(before.balanced)],
  ["beforePairs", String(history.models["first-9b/full"].both_correct)],
  ["callGains", String(before.reader_minus_model.gained)], ["callLosses", String(before.reader_minus_model.lost)],
  ["callSpread", spread("socialite")], ["noteSpread", spread("grounded")],
  ["persistent", String(singles.primary.persistent.filter(Boolean).length)],
  ["noteAverage", callScore(singles.note.average)], ["noteBoth", String(pairs.note.both)],
  ["noteComplete", String(swaps.note.complete)],
  ["noteInterval", binary.models[binary.primary].grounded_minus_model.paired_95_pp.join(" to ")],
  ["primaryTime", duration(singles.primary.key)], ["noteTime", duration(singles.note.key)],
  ["chip", timing.chip],
  ["brier", binary.models[binary.primary].brier.toFixed(3)], ["beforeBrier", before.brier.toFixed(3)],
  ["highCalls", String(binary.models[binary.primary].at_least_90)],
  ["highRight", String(binary.models[binary.primary].correct_at_least_90)],
  ["highHistory", String(history.models[history.primary].at_least_90)],
  ["highHistoryRight", String(history.models[history.primary].correct_at_least_90)],
  ["historyGains", String(earlierTurns.gained)], ["historyLosses", String(earlierTurns.lost)],
  ["lastOnly", callScore(binary.models["socialite/last"].balanced)],
  ["aloneCalls", callScore(binary.models["socialite/alone"].balanced)],
  ["forcedIntent", callScore(binary.models["socialite/intent"].balanced)],
  ["native", callScore(binary.models["judge/native"].balanced)],
  ["fitted", callScore(binary.models["judge/fitted"].balanced)],
  ["judgeInterval", binary.models["judge/fitted"].fitted_minus_native.paired_95_pp.join(" to ")],
  ["nativePairs", String(history.models["judge/native"].both_correct)],
  ["fittedPairs", String(history.models["judge/fitted"].both_correct)],
  ["call", renderToString(() => Call({ scope: conversation(pairs, initialCall) }))],
  ["signalBrowser", renderToString(() => Passages({ scope: passageView(signalRows) }))],
  ["wholePassages", fraction(signals.correct, signals.passages)],
  ["multiplePassages", fraction(signals.multiple_correct, signals.multiple)],
  ["emptyPassages", fraction(signals.empty_correct, signals.empty)],
  ["impliedSignals", fraction(signals.items.implied.matched, signals.items.implied.expected)],
  ["signalPairs", fraction(signals.both_correct, signals.pairs)],
  ["agreementPassages", fraction(bestAgreement, demonstrations.scores.passages)],
  ["originalPassages", String(demonstrations.scores.correct)],
  ["total", report.total.toLocaleString("en-US")], ["notes", String(report.notes)],
  ["literalErrors", fraction(report.full.falseLiteral, reader.by_label.literal.correct + report.full.falseLiteral)],
  ["dialogue", String(reader.dialogue.rows)], ["rightNotes", String(reader.notes.correct)],
  ["withLine", String(reader.dialogue.correct)], ["withoutLine", String(reader.dialogue_without_context.correct)],
  ["complete", fraction(reader.crossed_all_four, reader.crossed_scenarios)],
  ["controlComplete", fraction(reference.crossed_all_four, reference.crossed_scenarios)],
  ["originalComplete", fraction(prior.crossed_all_four, prior.crossed_scenarios)],
  ["challenges", challenges.join("")], ["studies", studyRows.join("")],
  ["binaryIrony", binaryIrony.join("")],
  ["captions", fraction(studies.caption_description.positive, studies.caption_description.pairs)],
  ["playful", String(studies.caption_description.joke_or_sarcasm)],
  ["invariants", fraction(reader.invariant_both, reader.invariant_pairs)],
  ["headChoices", String(reader.head_top1)], ["simpleChoices", String(reference.head_top1)],
  ["prior", graph.prior],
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
  ["againstFirst", vs_original.paired_95_pp.join(" to ")],
  ["confirmation", fraction(confirmation.reader.correct, confirmation.reader.rows)],
  ["confirmationMistakes", String(confirmation.reader.false_literal)],
  ["chart", renderToString(() => Chart({
    scope: { ...graph, compare: true, baseline: "alone", detail: detail(graph.bars[0], "alone") },
  }))],
  ["examples", renderToString(() => Examples({ scope: example(report.pairs, initial) }))],
  ["scores", scores.map(([name, row]) => `<tr><th scope="row">${name}</th><td>${row.correct}</td>`
    + `<td>${row.solved}</td><td>${row.undecided}</td><td>${row.falseLiteral}</td></tr>`).join("")],
];
const page = fill(await Bun.file("site/index.html").text(), fields);
// Put measured lengths in the stylesheet so the page needs no inline styles or scripts.
const sizes = graph.bars.map((b, i) =>
  `.column:nth-child(${i + 1}){--full:${b.fullLabel};--alone:${b.aloneLabel};--control:${b.controlLabel};--prior:${b.priorLabel}}`).join("\n");
const bundle = await Bun.build({ entrypoints: ["site/report.ts"], target: "browser", minify: true });
if (!bundle.success) throw new AggregateError(bundle.logs, "Could not bundle Moonshine");
await mkdir(out, { recursive: true });
await Bun.write(`${out}/index.html`, page);
await Bun.write(`${out}/style.css`, `${await Bun.file("site/style.css").text()}\n${sizes}\n`);
await Bun.write(`${out}/report.js`, bundle.outputs[0]);
await Bun.write(`${out}/readings.json`, readings);
await Bun.write(`${out}/results.json`, summary);
await Bun.write(`${out}/signals.json`, JSON.stringify(signalRows));
await Bun.write(`${out}/exchanges.json`, JSON.stringify(exchanges.data));
await Bun.write(`${out}/emotions.json`, JSON.stringify(feelings.data));
await Bun.write(`${out}/focus.json`, JSON.stringify(focus.data));
await Bun.write(`${out}/stakes.json`, JSON.stringify(stories.data));
await Bun.write(`${out}/requirements.json`, JSON.stringify(scenarios.data));
await Bun.write(`${out}/choices.json`, JSON.stringify(choices.data));
await Bun.write(`${out}/voices.json`, JSON.stringify(voices.data));
await Bun.write(`${out}/sharing.json`, JSON.stringify(sharing.data));
await Bun.write(`${out}/lines.json`, JSON.stringify(lines.data));
await Bun.write(`${out}/scores.csv`, csv.join("\r\n") + "\r\n");
await cp("benchmarks/later/scores.json", `${out}/later.json`);
await cp(`${followup}/crossed.json`, `${out}/crossed.json`);
for (const name of ["calls", "history"]) {
  await cp(`${followup}/${name}.json`, `${out}/${name}.json`);
  await cp(`${followup}/regression/${name}.json`, `${out}/first-${name}.json`);
}
await Bun.write(`${out}/moonshine-LICENSE.txt`, Bun.file("node_modules/@tschk/moonshine-dom/LICENSE"));
for (const asset of ["_headers", "mark.svg", "fonts"]) await cp(`site/${asset}`, `${out}/${asset}`, { recursive: true });
await cp("benchmarks/benchmark.png", `${out}/benchmark.png`);
console.log(`${version} + Moonshine: ${report.total} ${split} rows, ${report.pairs.length} pairs → ${out}`);
