import assert from "node:assert/strict";
import { emotions, reactions, writerModel } from "./emotions";
import { requirements } from "./requirements";
import { exchanges } from "./signals";
import { firstReading, stakes } from "./stakes";

const models = new Map([
  ["socialite", "Socialite"], ["tone", "Pipecat Tone"], ["qwen", "Qwen3.5-9B"],
  ["roberta", "SamLowe RoBERTa"], ["modern-base", "Cirimus ModernBERT base"],
  ["modern-large", "Cirimus ModernBERT large"], ["modern-english", "Fyaronskiy ModernBERT large"],
  ["vvg", "VvG-1"], ["ultra", "Cirimus UltraBERT"], ["emoaxis", "EmoAxis"],
]);

function sha(data: string | Uint8Array) {
  return new Bun.CryptoHasher("sha256").update(data).digest("hex");
}

function row(name: string, score: number, suffix: string, extra: string[], local: boolean) {
  assert(Number.isFinite(score) && score >= 0 && score <= 1);
  const meter = `<meter aria-hidden="true" min="0" max="1" value="${score}"></meter>`;
  return `<tr${local ? ' class="local"' : ""}><th scope="row">${name}</th>`
    + `<td>${meter}<b>${(score * 100).toFixed(2)}${suffix}</b></td>`
    + extra.map(text => `<td>${text}</td>`).join("") + "</tr>";
}

function gap(report: unknown, delta: number, field: "interval" | "simultaneous" = "simultaneous") {
  assert(report && typeof report === "object" && "delta" in report && typeof report.delta === "number"
    && Math.abs(report.delta - delta) < 1e-12);
  const bounds = field === "interval" && "interval" in report ? report.interval
    : "simultaneous" in report ? report.simultaneous : null;
  assert(Array.isArray(bounds) && bounds.length === 2 && bounds.every(Number.isFinite));
  const signed = (p: number) => (p * 100).toFixed(2).replace(/^-/, "−");
  return `<td>${signed(delta)}<small>${bounds.map(signed).join(" to ")}</small></td>`;
}

export async function focusReport(outside: { key: string; name: string }[]) {
  const root = "benchmarks/affect/focus";
  const report = await Bun.file(`${root}/comparison.json`).json();
  const transfer = await Bun.file(`${root}/transfer.json`).json();
  const head = await Bun.file("socialite/writer.npz").bytes();
  assert.equal(sha(head), transfer.writer);
  assert.deepEqual(transfer.labels, report.labels);
  const writing = await Bun.file("data/affect/focus.tsv").text();
  assert.equal(sha(writing), report.sha256.writing);
  for (const part of ["fit", "development"]) {
    assert.equal(sha(await Bun.file(`${root}/${part}.json`).bytes()), report.sha256[part]);
  }
  const messages = writing.trimEnd().split("\n").slice(1).map(line => {
    const [id, form, label, text] = line.split("\t");
    const n = Number(id.slice(-2));
    const batch = (n >= 9 && n <= 16) || n >= 25 ? 2 : 1;
    return { id, form, label, text, n, order: batch + sha(`focus:${id}`) };
  }).sort((a, b) => a.order.localeCompare(b.order, "en"));
  const positions = new Map(messages.map(({ id }, i) => [id, i]));
  assert.equal(positions.size, 256);
  const pairs = messages.flatMap(({ id, n }, i) => {
    if (n < 17 || n > 24) return [];
    const j = positions.get(id.slice(0, -2) + (n + 8));
    assert(j !== undefined && i < 128 && j >= 128);
    return [[i, j]];
  });
  const names = new Map([
    ...models, ["joint", writerModel], ["output", "Writer test, scores only"], ["hidden", "Writer test, state only"],
    ["names", "Writer question alone"], ["calibrated", "Writer question, calibrated"],
    ["ordinary", "Both readings, by frequency"], ["combined", "Both readings, balanced"],
  ]);
  for (const [key, name] of models) names.set(`balanced-${key}`, `${name}, balanced`);
  const readers = await Promise.all(Object.keys(report.readers).map(async key => {
    const name = names.get(key) ?? outside.find(r => r.key === key)?.name;
    assert(name, `Unknown writer test reader: ${key}`);
    const { decisions, correct, singles, pairs: both } = report.readers[key];
    assert(typeof decisions === "string" && decisions.length === messages.length);
    const hit = messages.map((m, i) => m.label === report.labels[decisions.charCodeAt(i) - 65]);
    assert.equal(correct, hit.filter(Boolean).length);
    assert.equal(singles, messages.filter((m, i) => m.n <= 16 && hit[i]).length);
    assert.equal(both, pairs.filter(([a, b]) => hit[a] && hit[b]).length);
    if (!names.has(key)) {
      for (const n of [0, 1]) {
        const raw = await Bun.file(`${root}/answers/${key}/${n + 1}.txt`).text();
        assert.equal(sha(raw), report.sha256[key][n]);
        const packet: string[] = [...decisions.slice(n * 128, (n + 1) * 128)].map((c, i) => `${String(i + 1).padStart(3, "0")} ${c}`);
        assert.deepEqual(raw.trimEnd().split("\n").map(s => s.trim().replace(/\s+/g, " ")).sort(), packet);
      }
    }
    return { key, name, decisions, correct: Number(correct), singles: Number(singles), both: Number(both) };
  }));
  const data = { labels: report.labels, pairs, messages: messages.map(({ text, label, form }) => ({ text, label, form })),
    readers: readers.map(({ name, decisions }) => ({ name, decisions })) };
  const examples = reactions(data);
  const ranked = readers.toSorted((a, b) => b.correct - a.correct || a.name.localeCompare(b.name, "en"));
  const candidate = report.readers.joint;
  const best = ranked.find(r => !names.has(r.key));
  assert(best);
  const scores = ranked.map(r => row(r.name, r.correct / messages.length, "%", [`${r.both}/64`, `${r.singles}/128`], r.key === "joint"));
  const gaps = ranked.filter(r => r.key !== "joint").map(({ key, name, correct }) =>
    `<tr><th scope="row">${name}</th>${gap(report.gaps[key], (candidate.correct - correct) / messages.length)}</tr>`);
  const test = await Bun.file(`${root}/test.json`).json();
  const previous = Bun.file("benchmarks/affect/choice-fusion/test.json");
  assert.equal(sha(await Bun.file(`${root}/transfer.json`).bytes()), test.selection);
  assert.equal(sha(await previous.bytes()), test.previous);
  assert.deepEqual(test.labels, report.labels);
  assert.equal(test.labels[0], "neutral");
  const earlier = await previous.json();
  assert.equal(test.rows, earlier.rows);
  for (const key of Object.keys(earlier.readers)) assert.deepEqual(test.results[key], earlier.readers[key]);
  const support = earlier.readers.socialite.confusion.map((r: number[]) => r.reduce((n, x) => n + x, 0));
  const neutralErrors = (key: string) => support[0] - test.results[key].confusion[0][0];
  const human = Object.keys(test.results).map(key => {
    const name = key === "writer" ? writerModel : key === "socialite" ? "Socialite, original" : names.get(key);
    assert(name, `Unknown transfer reader: ${key}`);
    const { confusion, balanced, accuracy, correct } = test.results[key];
    const hits = confusion.map((r: number[], i: number) => {
      assert.equal(r.reduce((n, x) => n + x, 0), support[i]);
      return r[i];
    });
    assert.equal(correct, hits.reduce((n: number, x: number) => n + x, 0));
    assert.equal(accuracy, correct / test.rows);
    assert(Math.abs(balanced - hits.reduce((n: number, x: number, i: number) => n + x / support[i], 0) / 8) < 1e-12);
    return { name, balanced, html: row(name, balanced, "%", [`${(accuracy * 100).toFixed(2)}%`,
      String(neutralErrors(key))], key === "writer") };
  }).sort((a, b) => b.balanced - a.balanced || a.name.localeCompare(b.name, "en"));
  const accounts = await Bun.file(`${root}/accounts.json`).json();
  assert.equal(accounts.source.writer, transfer.writer);
  assert.deepEqual(accounts.labels, [...report.labels, "rejected"]);
  assert.deepEqual(accounts.counts, [48, 48, 0, 48, 48, 48, 48, 48]);
  assert.equal(accounts.rows, 336);
  assert.equal(accounts.common, 330);
  const masked = Object.entries({ writer: writerModel, question: "Writer question alone", average: "Average",
    calibrated: "Calibrated average", original: "Socialite, original", tone: "Pipecat Tone" }).map(([key, name]) => {
    const { correct, common, confusion, false_feelings, rejected } = accounts.readers[key];
    let total = 0;
    for (const [i, n] of accounts.counts.entries()) {
      assert.equal(confusion[i].reduce((a: number, b: number) => a + b, 0), n);
      total += confusion[i][i];
    }
    assert.equal(correct, total);
    assert.equal(rejected, key === "tone" ? accounts.rows - accounts.common : 0);
    assert.equal(false_feelings, accounts.counts[0] - confusion[0][0] - confusion[0][8]);
    assert(common <= correct && correct - common <= accounts.rows - accounts.common);
    return { correct, html: row(name, correct / accounts.rows, "%", [String(common), String(false_feelings)], key === "writer") };
  }).sort((a, b) => b.correct - a.correct);
  const selection = await Bun.file("benchmarks/affect/masked/selection.json").bytes();
  const fit = JSON.parse(new TextDecoder().decode(selection));
  const { fit: frozen, twelve } = await Bun.file("benchmarks/affect/masked/comparison.json").json();
  assert.equal(sha(selection), frozen);
  assert.equal(fit.source.previous, accounts.source.panel);
  assert.equal(fit.source.specialists, sha(await Bun.file("training/masked_models.json").bytes()));
  assert.deepEqual(twelve.counts, fit.source.counts.test);
  assert.deepEqual(twelve.labels, fit.source.labels);
  assert.equal(twelve.selected, fit.selected);
  assert(["joint", "together"].includes(twelve.selected));
  const counts: number[] = twelve.counts;
  assert.equal(counts.length, 12);
  assert(counts.every(n => Number.isInteger(n) && n >= 40));
  assert.equal(counts.reduce((a, b) => a + b), twelve.rows);
  const none = twelve.labels.indexOf("none");
  assert(none >= 0);
  const events = [[twelve.selected, "Socialite, selected"], ["state", "9B, state only"], ["question", "9B question alone"],
    ["deberta", "BamNLP DeBERTa-v3"], ["xlmr", "BamNLP XLM-R"]].map(([key, name]) => {
    const { confusion, correct, macro, false_feelings } = twelve.results[key];
    const matrix: number[][] = confusion;
    assert.equal(matrix.length, counts.length);
    let hits = 0, score = 0;
    for (const [i, line] of matrix.entries()) {
      assert.equal(line.length, counts.length + 1);
      assert(line.every(n => Number.isInteger(n) && n >= 0));
      assert.equal(line.at(-1), 0);
      assert.equal(line.reduce((a, b) => a + b), counts[i]);
      hits += line[i];
      score += 2 * line[i] / (counts[i] + matrix.reduce((sum, r) => sum + r[i], 0));
    }
    assert(Math.abs(score / counts.length - macro) < 1e-12);
    assert.equal(hits, correct);
    assert.equal(counts[none] - matrix[none][none], false_feelings);
    return { name, macro, html: row(name, macro, "", [String(hits), String(false_feelings)], key === twelve.selected) };
  }).sort((a, b) => b.macro - a.macro || a.name.localeCompare(b.name, "en"));
  return { data, examples, fields: new Map([
    ["focusRows", scores.join("")], ["focusGaps", gaps.join("")], ["focusSettings", String(readers.length)],
    ["eventReaders", events.map(r => r.html).join("")], ["eventAccounts", String(twelve.rows)],
    ["eventNeutral", String(counts[none])], ["eventCorrect", String(twelve.results[twelve.selected].correct)],
    ["maskedRows", masked.map(r => r.html).join("")], ["maskedWriter", String(accounts.readers.writer.correct)],
    ["maskedQuestion", String(accounts.readers.question.correct)], ["maskedAverage", String(accounts.readers.average.correct)],
    ["writerComments", human.map(r => r.html).join("")], ["writerNeutral", support[0].toLocaleString("en-US")],
    ["writerFalse", String(neutralErrors("writer"))], ["oldFalse", String(neutralErrors("socialite"))],
    ["writerAgree", test.agreement.same.rows.toLocaleString("en-US")], ["writerBothWrong", String(test.agreement.same.errors.writer)],
    ["focusCorrect", String(candidate.correct)], ["focusPairs", String(candidate.pairs)],
    ["focusNames", String(report.readers.names.correct)], ["focusNamePairs", String(report.readers.names.pairs)],
    ["writerBytes", head.byteLength.toLocaleString("en-US")],
    ["focusOriginal", String(report.readers.socialite.correct)], ["focusOldPairs", String(report.readers.socialite.pairs)],
    ["focusBest", best.name], ["focusBestCorrect", String(best.correct)], ["focusBestPairs", String(best.both)],
    ["focusOutput", String(report.readers.output.correct)], ["focusDirect", String(report.readers["balanced-qwen"].correct)],
  ]) };
}

export async function requirementReport() {
  const report = await Bun.file("benchmarks/affect/conditions/comparison.json").json();
  const writing = await Bun.file("data/affect/conditions.tsv").text();
  assert.equal(sha(writing), report.writing);
  assert.equal(sha(await Bun.file("training/conditions.md").bytes()), report.plan);
  const situations = writing.trimEnd().split("\n").slice(1).map(line => line.split("\t"));
  const { raw, both } = report.results;
  const data = { situations, direct: raw.decisions, trained: both.decisions };
  const examples = requirements(data);
  const fields = new Map<string, string>();
  for (const [i, { cells }] of examples.readers.entries()) {
    const complete = cells.filter(([wish, need], j) => wish === Math.floor(j / 3) % 3 && need === j % 3).length;
    const unsupported = cells.filter(([, need], j) => need === 0 && j % 3 !== 0).length;
    const saved = i ? both : raw;
    assert.equal(complete, saved.complete);
    assert.equal(unsupported, saved.requirement.unsupported);
    fields.set(i ? "jointTrained" : "jointDirect", String(complete));
    fields.set(i ? "extraTrained" : "extraDirect", String(unsupported));
  }
  return { fields, data, examples };
}

export async function preferenceReport(outside: { key: string; name: string }[], study: "preferences" | "current") {
  const root = `benchmarks/affect/${study}`;
  const report = await Bun.file(`${root}/comparison.json`).json();
  const writing = await Bun.file(`data/affect/${study}.tsv`).text();
  const fresh = study === "current";
  const source = fresh ? report.source : report;
  const candidate = fresh ? "source" : "combined";
  const prefix = fresh ? "current" : "preference";
  assert.equal(sha(writing), source.writing);
  assert.equal(sha(await Bun.file(`${root}/answers/local.json`).bytes()), report.local);
  assert.equal(sha(await Bun.file("benchmarks/affect/preferences/answers/fit.json").bytes()), source.fit);
  const situations = writing.trimEnd().split("\n").slice(1).map(line => line.split("\t"));
  assert.equal(situations.length, 48);
  const names = new Map([
    ["combined", "Local 9B, trained"], ["question", "Local 9B, question only"],
    ["state", "Internal state only"], ["scores", "Answer scores only"], ["words", "Words only"],
  ]);
  if (fresh) {
    names.set("source", "Local 9B, evidence check");
    names.set("hint_letters_first", "Reminder, first letter");
    names.set("hint_words_mean", "Reminder, mean word scores");
    names.set("first", "One evidence order");
    names.set("binary", "Two evidence categories");
    names.set("old_direction", "Original direction");
    names.set("old_presence", "Original evidence decision");
  }
  assert(Object.keys(report.outside).length > 0);
  for (const key of Object.keys(report.outside)) {
    const reader = outside.find(r => `outside/${r.key}` === key);
    assert(reader, `Unknown preference reader: ${key}`);
    names.set(key, reader.name);
    const receipts = await Promise.all([1, 2, 3].map(async n =>
      sha(await Bun.file(`${root}/answers/${reader.key}/${n}.txt`).bytes())));
    assert.deepEqual(receipts, report.outside[key]);
  }
  const { results } = report;
  assert.deepEqual(Object.keys(results).sort(), [...names.keys()].sort());
  const rows = [...names].map(([key, name]) => {
    const { decisions, correct, complete, invented } = results[key];
    assert(Array.isArray(decisions) && decisions.length === 144 && decisions.every(v => [-1, 0, 1, 2].includes(v)));
    const matched = decisions.map((v, i) => v === i % 3);
    const solved = situations.filter((_, i) => matched.slice(3 * i, 3 * i + 3).every(Boolean)).length;
    assert.equal(solved, complete);
    assert.equal(matched.filter(Boolean).length, correct);
    assert.equal(decisions.filter((v, i) => i % 3 === 2 && (v === 0 || v === 1)).length, invented);
    const html = `<tr${key === candidate ? ' class="local"' : ""}><th scope="row">${name}</th>`
      + `<td>${solved}</td><td>${correct}</td><td>${invented}</td></tr>`;
    return { solved, name, html };
  }).sort((a, b) => b.solved - a.solved || a.name.localeCompare(b.name, "en"));
  const estimate = report.gaps.question;
  assert.equal(estimate.gap, (results[candidate].complete - results.question.complete) / 48);
  const fields = new Map([
    [`${prefix}Rows`, rows.map(r => r.html).join("")],
    [`${prefix}Complete`, String(results[candidate].complete)], [`${prefix}Before`, String(results.question.complete)],
    [`${prefix}Range`, estimate.simultaneous.map((v: number) => (v * 100).toFixed(1).replace(/^-/, "−")).join(" to ")],
  ]);
  if (fresh) {
    const readers = [...names].map(([key, name]) => ({ name, decisions: results[key].decisions }));
    return { fields, data: { situations, readers } };
  }
  const index = situations.findIndex(row => row[0] === "C03");
  assert(index >= 0 && situations[index].length === 7);
  const [, person, goal, option, ...versions] = situations[index];
  const labels = ["Wants to", "Would rather not", "Unclear"];
  const examples = versions.map((text, i) => {
    const pick = results[candidate].decisions[3 * index + i];
    return `<div><blockquote>${Bun.escapeHTML(text)}</blockquote>`
      + `<p>Writer: ${labels[i]}. Trained reader: <strong class="${pick === i ? "correct" : "missed"}">`
      + `${labels[pick] ?? "No answer"} ${pick === i ? "✓" : "✕"}</strong></p></div>`;
  });
  fields.set("preferenceExamples", examples.join(""));
  fields.set("preferenceQuestion", Bun.escapeHTML(`${person} has a goal: to ${goal}. Does ${person} want to ${option}?`));
  return { fields, data: null };
}

export async function stakesReport(storyReaders: { key: string; name: string }[]) {
  const root = "benchmarks/affect/stakes";
  const report = await Bun.file(`${root}/comparison.json`).json();
  const writing = await Bun.file("data/affect/stakes.tsv").text();
  assert.equal(sha(writing), report.writing);
  assert.equal(sha(await Bun.file(`${root}/answers/local.jsonl`).bytes()), report.local);
  const stories = writing.trimEnd().split("\n").slice(1).map(line => {
    const [id, name, left, right, ending, a, b, c, d, first, second, x, y] = line.split("\t");
    return { id, name, ending, events: [a, b, c, d],
      versions: [{ opening: left, key: [first, x] }, { opening: right, key: [second, y] }] };
  });
  const results = { ...report.results };
  const rank = await Bun.file(`${root}/rank/comparison.json`).json();
  const answers = await Bun.file(`${root}/rank/answers.json`).bytes();
  assert.equal(rank.answers, sha(answers));
  const { writing: source, earlier } = JSON.parse(new TextDecoder().decode(answers));
  assert.equal(source, report.writing);
  const reactionBytes = await Bun.file(`${root}/reactions/comparison.json`).bytes();
  assert.equal(earlier, sha(reactionBytes));
  const reaction = JSON.parse(new TextDecoder().decode(reactionBytes));
  assert.equal(reaction.answers, sha(await Bun.file(`${root}/reactions/answers.json`).bytes()));
  assert.deepEqual(reaction.results.both, rank.results.both);
  // The later runs store positions in each story’s shuffled list. Replay the earlier choices as a check.
  const feelings = new Set(stories.flatMap(s => s.versions.map(v => v.key[0])));
  assert.equal(feelings.size, 6);
  const orders = stories.map(({ id }) => {
    const byKey = (a: string, b: string) => sha(`stakes:${id}:${a}`).localeCompare(sha(`stakes:${id}:${b}`));
    return [[...feelings].sort(byKey), [..."abcd"].sort(byKey)];
  });
  for (const key of ["free", "reverse_greedy", "combined", "names", "descriptions", "both", "rank"]) {
    const run = key === "rank" ? rank.results.rank : reaction.results[key];
    const decisions = run.decisions.map(([feeling, cause]: [number, number], i: number) => {
      const [names, events] = orders[Math.floor(i / 2)];
      return [feeling === -1 ? null : names[feeling], cause === -1 ? null : events[cause]];
    });
    if (key in results) assert.deepEqual(decisions, results[key].decisions);
    else results[key] = { ...run, decisions };
  }
  const names = new Map([["free", firstReading]]);
  const opponents = Object.keys(report.answers).sort();
  assert(opponents.length > 0);
  for (const key of opponents) {
    const reader = storyReaders.find(r => `outside/${r.key}` === key);
    assert(reader, `Unknown story reader: ${key}`);
    names.set(key, reader.name);
    for (const part of ["emotion-1", "emotion-2", "cause-1", "cause-2"]) {
      assert.equal(sha(await Bun.file(`${root}/answers/${reader.key}/${part}.txt`).bytes()), report.answers[key][part]);
    }
  }
  const controls = new Map([
    ["combined", "Both directions"], ["greedy", "Feeling first"], ["reverse_greedy", "Event first"],
    ["joint", "Best pair"], ["pooled_greedy", "Feeling first, four orders"], ["pair_vote", "Pair vote"],
    ["pooled_joint", "Best pair, four orders"], ["reverse", "Event first, four orders"], ["ending", "Ending alone"],
    ["names", "Names, six orders"], ["descriptions", "Descriptions alone"],
    ["both", "Names and descriptions"], ["rank", "Trained ranker"],
  ]);
  for (const [key, name] of controls) names.set(key, name);
  assert.deepEqual(Object.keys(results).sort(), [...names.keys()].sort());
  const readers = [...names].map(([key, name]) => ({ name, decisions: results[key].decisions }));
  const data = { stories, readers };
  const examples = stakes(data);
  const lines = [...names].map(([key, name], i) => {
    const run = results[key];
    const picks = examples.pairs.map(pair => pair.versions.map(v => v.picks[i]));
    const solved = picks.filter(pair => pair.every(p => p.correct)).length;
    const answers = picks.flat();
    assert.equal(solved, run.pairs);
    assert.equal(answers.filter(p => p.correct).length, run.stories);
    assert.equal(answers.filter(p => p.feelingRight).length, run.emotion);
    assert.equal(answers.filter(p => p.causeRight).length, run.cause);
    const marked = key === "free" || key === "combined";
    const html = `<tr${marked ? ' class="local"' : ""}><th scope="row">${name}</th>`
      + `<td>${solved}</td><td>${run.stories}</td><td>${run.emotion}</td><td>${run.cause}</td></tr>`;
    return { key, name, solved, html };
  }).sort((a, b) => b.solved - a.solved || a.name.localeCompare(b.name, "en"));
  const gaps = lines.filter(r => r.key.startsWith("outside/")).map(({ key, name, solved }) => {
    const estimate = report.free_gaps[key];
    const bounds = gap({ ...estimate, delta: estimate.gap }, (results.free.pairs - solved) / stories.length);
    return `<tr><th scope="row">${name}</th><td>${estimate.better}</td><td>${estimate.worse}</td>${bounds}</tr>`;
  });
  assert.equal(results.ending.pairs, 0);
  return { data, examples, fields: new Map([
    ["stakesRows", lines.filter(r => !controls.has(r.key)).map(r => r.html).join("")],
    ["stakesControls", lines.filter(r => controls.has(r.key)).map(r => r.html).join("")],
    ["stakesGaps", gaps.join("")], ["stakesPairs", String(results.free.pairs)],
    ["stakesStories", String(results.free.stories)], ["stakesCombined", String(results.combined.pairs)],
    ["stakesFeeling", String(results.greedy.pairs)], ["stakesEvent", String(results.reverse_greedy.pairs)],
    ["stakesNames", String(results.names.pairs)], ["stakesDescriptions", String(results.descriptions.pairs)],
    ["stakesBoth", String(results.both.pairs)], ["stakesRank", String(results.rank.pairs)],
    ["stakesCeiling", String(rank.ceiling)],
  ]) };
}

export async function causeReport() {
  const report = await Bun.file("benchmarks/affect/emobench/comparison.json").json();
  assert.equal(report.protocol, sha(await Bun.file("training/emobench.md").bytes()));
  assert.equal(report.pins, sha(await Bun.file("training/emobench.json").bytes()));
  const { targets, by_reader: runs } = report.matched;
  assert.equal(targets, 193);
  assert.equal(report.reconstruction.targets, 200);
  const names = new Map([
    ["free", firstReading], ["gpt-4", "GPT-4"], ["gpt-3.5-turbo", "GPT-3.5 Turbo"],
    ["Baichuan2-53B", "Baichuan2 53B"], ["Baichuan2-13B-Chat", "Baichuan2 13B Chat"],
    ["Baichuan2-7B-Chat", "Baichuan2 7B Chat"], ["Llama-2-13b-chat-hf", "Llama 2 13B Chat"],
    ["Llama-2-7b-chat-hf", "Llama 2 7B Chat"], ["Qwen-14B-Chat", "Qwen 14B Chat"],
    ["Qwen-7B-Chat", "Qwen 7B Chat"], ["Yi-6B-Chat", "Yi 6B Chat"],
    ["chatglm3-66b", "ChatGLM3 66B"], ["chatglm3-6b", "ChatGLM3 6B"], ["random", "Random"],
  ]);
  assert.deepEqual(Object.keys(report.matched.archive).sort(), [...names.keys()].slice(1).sort());
  const percent = (value: number) => `${(100 * value).toFixed(2)}%`;
  const score = (key: string) => {
    const run = runs[key];
    assert.equal(run.attempts, targets * 4);
    assert.equal(run.by_order.reduce((n: number, count: number) => n + count, 0), run.correct);
    assert.equal(run.correct / run.attempts, run.accuracy);
    return run.accuracy;
  };
  const rows = [...names].map(([key, name]) => {
    const local = key === "free";
    const method = local ? key : `first/${key}`;
    const first = score(method);
    const vote = local ? "Not run" : percent(score(`vote/${key}`));
    return { first, html: row(name, first, "%", [String(runs[method].all_orders), vote], local) };
  }).sort((a, b) => b.first - a.first);
  assert.equal(runs.pooled_joint.attempts, targets);
  const audit = await Bun.file("benchmarks/affect/emobench/groups.json").json();
  const { emotion_missing: emotion, cause_missing: cause, both_valid: valid } = audit.response_audit;
  const recovered = emotion.fixed + cause.fixed;
  assert.equal(emotion.attempts, runs.free.invalid_emotion);
  assert.equal(emotion.attempts + cause.attempts, runs.free.invalid_cause);
  assert.equal(valid.attempts + runs.free.invalid_cause, runs.free.attempts);
  assert.equal(valid.free, runs.free.correct);
  assert.equal(valid.free + valid.fixed - valid.lost + recovered, runs.greedy.correct);
  return new Map([
    ["causeRows", rows.map(r => r.html).join("")], ["causeFirst", percent(score("free"))],
    ["causeBlank", percent(score("blank/free"))], ["causePooled", String(runs.pooled_joint.correct)],
    ["causeStable", String(runs.free.all_orders)], ["causeChanged", String(runs.free.changes)],
    ["causeRestricted", percent(score("greedy"))], ["causeRecovered", String(recovered)],
    ["causeInvalid", String(runs.free.invalid_cause)], ["causeValid", String(valid.attempts)],
    ["causeFixed", String(valid.fixed)], ["causeLost", String(valid.lost)],
  ]);
}

export async function speakerReport() {
  const root = "benchmarks/affect/cei";
  const report = await Bun.file(`${root}/comparison.json`).json();
  assert.equal(report.fit, sha(await Bun.file(`${root}/fit.json`).bytes()));
  assert.equal(report.inputs.sources, sha(await Bun.file("training/cei.json").bytes()));
  assert.equal(report.inputs.protocol, sha(await Bun.file("training/cei.md").bytes()));
  const { zero_shot: direct, supervised: test } = report;
  const names = new Map([
    ["grok-4-1-fast-non-reasoning", "Grok 4.1 Fast, non-reasoning"], ["gemini-2.5-flash", "Gemini 2.5 Flash"],
    ["gpt-5-mini", "GPT-5 mini"], ["llama-3.1-70b", "Llama 3.1 70B Instruct"],
    ["qwen2.5-7b", "Qwen2.5-7B Instruct"], ["claude-sonnet-4-5", "Claude Sonnet 4.5"],
    ["deepseek-v3p1", "DeepSeek V3.1"],
  ]);
  assert.deepEqual(Object.keys(report.archived).sort(), [...names.keys()].sort());
  names.set("full", "Socialite, local Qwen3.5-9B");
  names.set("words", "Local, words only");
  names.set("situation", "Local, situation only");
  assert.deepEqual(Object.keys(direct.results).sort(), [...names.keys()].sort());
  assert.equal(direct.rows, 300);
  assert.equal(test.rows, 41);
  assert.deepEqual(test.labels, direct.labels);
  const speakers = [...names].map(([key, name]) => {
    const { confusion, correct, votes, missing, distinct } = direct.results[key];
    assert.equal(confusion.length, direct.labels.length);
    const sum = (column: (cells: number[], i: number) => number) =>
      confusion.reduce((count: number, cells: number[], i: number) => count + column(cells, i), 0);
    assert.equal(sum(cells => cells.reduce((n, x) => n + x, 0)), direct.rows);
    assert.equal(sum((cells, i) => cells[i]), correct);
    assert.equal(sum(cells => cells[direct.labels.length]), missing);
    assert.equal(distinct[1].correct + distinct[2].correct + distinct[3].correct, correct);
    assert(Number.isInteger(votes) && votes >= 0 && votes <= 3 * direct.rows);
    return { name, correct: Number(correct), html: row(name, correct / direct.rows, "%",
      [`${correct}/300`, `${votes}/900`], key === "full") };
  }).sort((a, b) => b.correct - a.correct || a.name.localeCompare(b.name, "en"));
  const { full, words, situation } = direct.results;
  const { votes, untrained, final } = test.results;
  const bounds = [...Object.keys(report.archived), "words"].map(key => direct.accuracy_gaps[key].simultaneous);
  assert(bounds.every(([lo, hi]) => lo <= 0 && hi >= 0));
  assert(test.error_reductions.untrained.simultaneous[0] > 0 && test.error_reductions.final.simultaneous[0] < 0);
  return new Map([
    ["speakerRows", speakers.map(r => r.html).join("")], ["speakerFull", String(full.correct)],
    ["speakerWords", String(words.correct)], ["speakerSituation", String(situation.correct)],
    ["speakerSplit", String(direct.distinct_votes[3])], ["speakerUnanimous", String(direct.distinct_votes[1])],
    ["speakerTrained", String(votes.correct)], ["speakerUntrained", String(untrained.correct)],
    ["speakerVoteError", votes.vote_error.toFixed(3)], ["speakerRawError", untrained.vote_error.toFixed(3)],
    ["speakerFinalError", final.vote_error.toFixed(3)],
  ]);
}

export async function sceneReport(outside: { key: string; name: string }[]) {
  const root = "benchmarks/affect/chiaro";
  const report = await Bun.file(`${root}/comparison.json`).json();
  const followup = await Bun.file(`${root}/field/comparison.json`).json();
  const changed = await Bun.file("benchmarks/affect/together/comparison.json").json();
  const writers = await Bun.file("benchmarks/affect/writers/comparison.json").json();
  const events = await Bun.file("benchmarks/affect/events/comparison.json").json();
  assert.equal(sha(await Bun.file(`${root}/selection.json`).bytes()), report.selection);
  assert.equal(sha(await Bun.file(`${root}/field/selection.json`).bytes()), followup.selection);
  assert.equal(followup.original, report.selection);
  assert.deepEqual(followup.sources, report.sources);
  assert.deepEqual(followup.labels, report.labels);
  for (const mode of ["five", "ten"]) {
    for (const [key, result] of Object.entries(report[mode].results)) {
      assert.deepEqual(followup[mode].results[key], result);
    }
  }
  assert.equal(sha(await Bun.file("benchmarks/affect/writers/fit.json").bytes()), writers.fit);
  assert.equal(events.sha256.fit, writers.fit);
  for (const [file, study] of [["together", changed], ["events", events]]) {
    assert.equal(study.sha256.selection, report.selection);
    assert.equal(sha(await Bun.file(`data/affect/${file}.tsv`).bytes()), study.sha256.writing);
    assert.deepEqual(study.labels, report.labels);
  }
  assert.equal(report.scenes, 100);
  assert.equal(report.selected, "paired");
  assert.equal(changed.selected, report.selected);
  assert.equal(events.selected, "mixed");
  const local = new Map([
    ["original", "Socialite, original"], ["direct", "Qwen3.5-9B, local"], ["paired", "Socialite, paired"],
    ["shared", "Shared scene"], ["answers", "Answer scores only"], ["one", "One person"],
    ["person", "Person first, question alone"], ["trained", "Person first, trained"],
  ]);
  const archive = new Map([
    ["openai_gpt_5_5", "GPT-5.5"], ["google_gemini_3_5_flash", "Gemini 3.5 Flash"],
    ["together_deepseek_v4_pro", "DeepSeek V4 Pro"], ["together_llama_3_3_70b_turbo", "Llama 3.3 70B Turbo"],
    ["together_qwen_3_6_plus", "Qwen 3.6 Plus"], ["qwen3_5_27b", "Qwen3.5-27B"], ["qwen3_5_9b", "Qwen3.5-9B, archive"],
    ["emollama_chat_7b", "EmoLLaMA Chat 7B"], ["emopillars_contextless", "Emo Pillars"],
    ["modernbert_base_goemotions", "ModernBERT base"], ["modernbert_large_goemotions", "ModernBERT large"],
  ]);
  const five = followup.five.results, ten = followup.ten.results;
  assert.deepEqual(new Set(Object.keys(ten)), new Set(local.keys()));
  assert.deepEqual(new Set(Object.keys(five)), new Set([...local.keys(), ...archive.keys()]));
  const ranking = [...local, ...archive].sort(([a, x], [b, y]) => five[b].macro - five[a].macro || x.localeCompare(y, "en"));
  const scores = ranking.map(([key, name]) => {
    const { macro, answered, missing, complete, correct } = five[key];
    assert.equal(answered + missing, 200);
    assert(complete * 2 <= correct && correct <= answered);
    return row(name, macro, "", [`${complete}/100`, `${answered}/200`, local.has(key) ? (ten[key].macro * 100).toFixed(2) : "Not run"], key === report.selected);
  });
  const names = new Map([...local, ["opposite", "Opposite partners only"], ["mixed", "Socialite, mixed partners"]]);
  function pairRows(results: Record<string, { pairs: number; same: number; opposite: number }>, selected: string) {
    const readers = Object.entries(results).map(([key, { pairs, same, opposite }]) => {
      const name = names.get(key) ?? outside.find(r => r.key === key)?.name;
      assert(name, `Unknown two-person reader: ${key}`);
      assert(pairs >= 0 && pairs <= Math.min(same, opposite) && Math.max(same, opposite) <= 40);
      return { key, name, pairs, same, opposite };
    }).sort((a, b) => b.pairs - a.pairs || a.name.localeCompare(b.name, "en"));
    return readers.map(r => row(r.name, r.pairs / 40, "%", [`${r.same}/40`, `${r.opposite}/40`], r.key === selected)).join("");
  }
  return new Map([
    ["sceneRows", scores.join("")], ["sceneMissing", String(report.absent_from_choices)],
    ["changedRows", pairRows(changed.readers, changed.selected)], ["eventRows", pairRows(events.readers, events.selected)],
    ["mixedComments", String(writers.held.mixed.complete)], ["oppositeComments", String(writers.held.opposite.complete)],
    ["mixedPairs", String(events.readers.mixed.pairs)], ["pairedPairs", String(events.readers.paired.pairs)],
    ["oppositePairs", String(events.readers.opposite.pairs)],
    ["bothHint", String(five.paired.complete)], ["bothUnaided", String(ten.paired.complete)],
    ["personHint", String(five.trained.complete)], ["personUnaided", String(ten.trained.complete)],
    ["changedPairs", String(changed.readers.paired.pairs)], ["forcedOpposites", String(changed.readers.paired.forced_opposites)],
  ]);
}

export async function exchangeReport(outside: { key: string; name: string }[]) {
  const root = "benchmarks/affect/passages";
  const [report, original, revised] = await Promise.all(
    ["comparison", "original", "socialite"].map(key => Bun.file(`${root}/${key}.json`).json()));
  const writing = await Bun.file("data/affect/test.tsv").text();
  assert.equal(sha(writing), report.split_sha256);
  const review = report.interpretation_review;
  for (const [key, record] of [["original", original], ["socialite", revised]]) {
    assert.equal(record.split_sha256, report.split_sha256);
    assert.deepEqual(record.results, report.results[key]);
    assert.deepEqual(record.without_previous, report.without_previous[key]);
  }
  const order: unknown = await Bun.file(`${root}/order.json`).json();
  assert(Array.isArray(order) && order.length === 4 && order.every((ids): ids is string[] =>
    Array.isArray(ids) && ids.length === 40 && ids.every(id => typeof id === "string")));
  const lines = writing.trimEnd().split("\n").slice(1).map(line => line.split("\t"));
  assert.deepEqual(order.flat().sort(), lines.map(([id]) => id).sort());
  const names = new Map([["socialite", "Revised Socialite"], ["original", "Original Socialite"]]);
  const responses = new Map<string, Map<string, unknown>>();
  for (const key of Object.keys(report.responses_sha256)) {
    const reader = outside.find(r => r.key === key);
    assert(reader, `Unknown passage reader: ${key}`);
    names.set(key, reader.name);
    const answers = await Promise.all([1, 2, 3, 4].map(i => Bun.file(`${root}/answers/${key}/${i}.txt`).bytes()));
    assert.deepEqual(answers.map(sha), report.responses_sha256[key]);
    const claims = new Map<string, unknown>();
    for (const [i, file] of answers.entries()) {
      for (const line of new TextDecoder().decode(file).trimEnd().split("\n")) {
        const match = /^(\d{3})\s+(.+)$/.exec(line);
        assert(match);
        const id: string | undefined = order[i][Number(match[1]) - 1];
        assert(id && !claims.has(id));
        claims.set(id, report.results[key].abstained.includes(id) ? null : JSON.parse(match[2]));
      }
    }
    assert.equal(claims.size, lines.length);
    responses.set(key, claims);
  }
  assert.deepEqual([...names.keys()].sort(), Object.keys(report.results).sort());
  const data = exchanges(lines.map(([id, previous, text, expected]) => {
    const first = original.answers[id];
    const others = [{ name: names.get("original"), missed: original.results.misses.includes(id),
      flagged: review.flagged.original.includes(id), claims: first.status === "abstained" ? null
        : first.signals.map((s: Record<string, string>) => [s.kind, s.person, s.basis, s.evidence, s.reading]) },
      ...Array.from(responses, ([key, claims]) => ({ name: names.get(key), missed: report.results[key].misses.includes(id),
        flagged: null, claims: claims.get(id) }))];
    return { id, previous, text, expected, development: false, ...revised.answers[id], others,
      missed: revised.results.misses.includes(id), flagged: review.flagged.socialite.includes(id) };
  }));
  const change = report.gaps.original;
  assert.equal(data.filter(r => r.others[0].missed && !r.missed).length, change.fixes);
  assert.equal(data.filter(r => !r.others[0].missed && r.missed).length, change.losses);
  assert.equal(data.filter(r => r.flagged).length, review.flagged.socialite.length);
  const targets = data.flatMap(p => p.expected === "-" ? [] : p.expected.split(";").map(item => item.split(":")[0]));
  const ranked = [...names].map(([key, name]) => {
    const r = report.results[key];
    assert.equal(r.passages, data.length);
    assert.equal(r.correct, data.filter(p => !r.misses.includes(p.id)).length);
    assert.equal(r.pairs, 40);
    assert.equal(r.multiple, 32);
    assert.equal(r.both_correct, [...Map.groupBy(data, p => p.text).values()]
      .filter(pair => pair.length === 2 && pair.every(p => !r.misses.includes(p.id))).length);
    const items = ["emotion", "want", "need"].map(kind => {
      const { matched, predicted, expected } = r.items[kind];
      assert.equal(expected, targets.filter(label => label === kind).length);
      assert(Number.isInteger(predicted) && Number.isInteger(matched) && matched >= 0 && matched <= Math.min(predicted, expected));
      return `<td>${matched}/${expected}<small>${predicted - matched} extra</small></td>`;
    }).join("");
    return { key, name, items, correct: r.correct, html: row(name, r.correct / data.length, "%",
      [`${r.both_correct}/40`, `${r.multiple_correct}/32`], key === "socialite") };
  }).sort((a, b) => b.correct - a.correct || a.name.localeCompare(b.name, "en"));
  const gaps = ranked.filter(r => r.key !== "socialite").map(({ key, name, correct }) =>
    `<tr><th scope="row">${name}</th>${gap(report.gaps[key], (revised.results.correct - correct) / data.length, "interval")}</tr>`);
  const roles = await Bun.file("benchmarks/affect/beneficiaries/comparison.json").json();
  const { full, alone } = roles.results.preferences_and_requirements;
  const { sample } = roles.source;
  for (const { counts, correct } of [full, alone]) {
    assert.equal(counts.other.other ?? 0, 0, "The reader now identified a request on someone else’s behalf");
    assert.equal(correct, counts.self.self);
    for (const label of ["self", "other"]) {
      const tally = Object.values<number>(counts[label]);
      assert(tally.every(n => Number.isInteger(n) && n >= 0));
      assert.equal(tally.reduce((a, b) => a + b, 0), sample[label]);
    }
  }
  return { data, fields: new Map([
    ["otherRequests", String(sample.other)], ["roleTurns", String(sample.self + sample.other)],
    ["rolesWithContext", String(full.correct)], ["rolesAlone", String(alone.correct)],
    ["rolesRejected", String(full.counts.self.rejected + full.counts.other.rejected)],
    ["rolesAbstained", String(full.counts.self.abstained + full.counts.other.abstained)],
    ["exchangeRows", ranked.map(r => r.html).join("")], ["exchangeGaps", gaps.join("")],
    ["signalRows", ranked.map(r => `<tr><th scope="row">${r.name}</th>${r.items}</tr>`).join("")],
    ["exchangeCorrect", String(revised.results.correct)], ["exchangeBefore", String(original.results.correct)],
    ["exchangePairs", String(revised.results.both_correct)], ["exchangeAlone", String(revised.without_previous.correct)],
    ["exchangeGains", String(change.fixes)], ["exchangeLosses", String(change.losses)],
    ["originalFlagged", String(review.flagged.original.length)],
    ["exchangeFlagged", String(review.flagged.socialite.length)], ["exchangeAdded", String(review.added.length)],
    ["reviewCount", String(review.unique)], ["reviewAgreed", String(review.agreed)],
  ]) };
}

export async function emotionReport(outside: { key: string; name: string }[]) {
  const [comments, transfer, fiction, subset, calibration, demos] = await Promise.all(
    ["test", "brighter", "eight-eight", "eight-test", "calibration", "demonstrations"]
      .map(name => Bun.file(`benchmarks/affect/${name}.json`).json()));
  const weights = await Bun.file("socialite/emotions.npz").bytes();
  assert.equal(sha(weights), calibration.socialite.revision, "The emotion classifier changed after calibration");
  assert.equal(demos.emotion, calibration.socialite.revision);
  assert.equal(demos.questions, sha(await Bun.file("benchmarks/affect/demonstrations.tsv").bytes()));
  const bakery = demos.outputs.recipe02;
  assert.deepEqual(bakery.emotions, []);
  const cutoff = (label: string) => calibration.socialite.thresholds[comments.labels.indexOf(label)];
  assert(comments.labels.every((label: string) => bakery.scores[label] < cutoff(label)));
  const writing = await Bun.file("data/affect/eight.tsv").text();
  assert.equal(sha(writing), fiction.sha256.writing);
  const messages = writing.trimEnd().split("\n").slice(1).map(line => line.split("\t"))
    .map(([id, label, form, text]) => ({ order: sha(`eight:${id}`), label, form, text }))
    .sort((a, b) => a.order.localeCompare(b.order, "en"))
    .map(({ label, form, text }) => ({ label, form, text }));
  assert.equal(messages.length, 256);
  assert.deepEqual(fiction.labels, subset.labels);
  const readers = Object.keys(fiction.readers).map(key => {
    const name = models.get(key) ?? outside.find(r => r.key === key)?.name;
    assert(name, `Unknown emotion reader: ${key}`);
    const { decisions, correct, forms } = fiction.readers[key];
    assert.equal(typeof decisions, "string");
    const right = messages.filter((m, i) => m.label === fiction.labels[decisions.charCodeAt(i) - 65]);
    assert.equal(right.length, correct, `${key} message order changed`);
    const indirect = right.filter(m => m.form === "indirect").length;
    assert.equal(indirect, forms.indirect);
    return { key, name, decisions, correct: right.length, indirect };
  }).sort((a, b) => b.correct - a.correct || a.name.localeCompare(b.name, "en"));
  for (const { key, decisions } of readers) {
    if (models.has(key)) continue;
    const raw = await Bun.file(`benchmarks/affect/answers/${key}.txt`).text();
    assert.equal(sha(raw), fiction.sha256[key]);
    const answers = [...decisions].map((letter, i) => `${String(i + 1).padStart(3, "0")} ${letter}`);
    assert.equal(raw.trimEnd(), answers.join("\n"), `Different published answers for ${key}`);
  }
  const data = { labels: fiction.labels, messages, readers: readers.map(({ name, decisions }) => ({ name, decisions })) };
  const examples = emotions(data);
  const eightRows = readers.map(r => row(r.name, r.correct / messages.length, "%", [`${r.indirect}/64`,
    subset.readers[r.key] ? `${(subset.readers[r.key].accuracy * 100).toFixed(2)}%` : "Not run"], r.key === "socialite"));

  const study = "benchmarks/affect/choice-fusion";
  const [stories, human, selection] = await Promise.all(["eight", "test", "selection"]
    .map(key => Bun.file(`${study}/${key}.json`).json()));
  const fit = sha(await Bun.file(`${study}/selection.json`).bytes());
  assert(selection.qualifies && Object.values(selection.criteria).every(value => value === true));
  for (const [run, raw] of [[stories, fiction], [human, subset]]) {
    assert.deepEqual(run.sha256, { ...raw.sha256, selection: fit });
    assert.deepEqual(run.labels, raw.labels);
    assert.equal(run.rows, raw.rows);
    for (const key of Object.keys(raw.readers)) assert.deepEqual(run.readers[key], raw.readers[key]);
  }
  const calibrated = new Map([["combined", "Both readings"], ["ordinary", "Both, by frequency"]]);
  for (const [key, name] of models) calibrated.set(`balanced-${key}`, name);
  assert.deepEqual([...calibrated.keys()].sort(), Object.keys(selection.fits).sort());
  const calibratedRows = [...calibrated].map(([key, name]) => {
    const { decisions, correct } = stories.readers[key];
    assert.equal(decisions.length, messages.length);
    assert.equal(correct, messages.filter((m, i) => m.label === fiction.labels[decisions.charCodeAt(i) - 65]).length);
    const { accuracy, balanced, recall, confusion } = human.readers[key];
    assert.equal(recall.length, 8);
    assert(recall.every((n: number, i: number) => n === confusion[i][i] / subset.readers.socialite.confusion[i]
      .reduce((a: number, b: number) => a + b, 0)));
    assert(Math.abs(balanced - recall.reduce((a: number, b: number) => a + b, 0) / 8) < 1e-12);
    assert.equal(accuracy, confusion.reduce((sum: number, row: number[], i: number) => sum + row[i], 0) / subset.rows);
    return { name, balanced, html: `<tr><th scope="row">${name}</th><td>${correct}</td>`
      + `<td>${(balanced * 100).toFixed(2)}%</td><td>${(accuracy * 100).toFixed(2)}%</td></tr>` };
  }).sort((a, b) => b.balanced - a.balanced || a.name.localeCompare(b.name, "en"));

  const specialists = [...models.keys()].filter(key => key !== "qwen" && key !== "tone");
  assert.deepEqual(Object.keys(subset.readers).sort(), [...models.keys()].sort());
  assert.deepEqual(Object.keys(calibration).sort(), specialists.toSorted());
  for (const key of specialists) assert.equal(subset.sha256[key], comments.readers[key].sha256);
  const groups = await Bun.file("benchmarks/affect/group_cutoffs.json").json();
  assert.equal(groups.previous, sha(await Bun.file("benchmarks/affect/brighter.json").bytes()));
  assert.equal(groups.source, sha(await Bun.file("benchmarks/affect/calibration.json").bytes()));
  assert.equal(groups.protocol, sha(await Bun.file("training/group_cutoffs.md").bytes()));
  assert.deepEqual(groups.labels, transfer.labels);
  const balanced = Object.fromEntries(Object.keys(groups.readers).map(key => {
    const { original, balanced } = groups.readers[key];
    for (const [field, value] of Object.entries(original)) assert.deepEqual(value, transfer.readers[key][field]);
    assert.deepEqual(balanced.expected, original.expected);
    assert.equal(balanced.rows, original.rows);
    return [key, balanced];
  }));
  const combined = await Bun.file("benchmarks/affect/within_group/comparison.json").json();
  const cutoffs = Bun.file("benchmarks/affect/within_group/cutoffs.json");
  assert.equal(combined.fit, sha(await cutoffs.bytes()));
  assert.equal((await cutoffs.json()).plan, sha(await Bun.file("training/within_group.md").bytes()));
  assert.equal(combined.previous, sha(await Bun.file("benchmarks/affect/group_cutoffs.json").bytes()));
  assert.equal(combined.brighter.source, groups.previous);
  const rules = ["noisy_or", "maximum", "direct", "mean"];
  const grouped = combined.brighter.readers;
  assert.deepEqual(Object.keys(grouped).sort(), specialists.toSorted());
  for (const key of specialists) {
    for (const [field, value] of Object.entries(balanced[key])) assert.deepEqual(grouped[key].maximum[field], value);
    for (const rule of rules) {
      assert.deepEqual(grouped[key][rule].expected, balanced[key].expected);
      assert.equal(grouped[key][rule].rows, balanced[key].rows);
    }
  }
  const ruleReports = rules.map(rule => ({ labels: groups.labels,
    readers: Object.fromEntries(specialists.map(key => [key, grouped[key][rule]])) }));
  for (const report of [comments, transfer, ...ruleReports]) {
    assert.deepEqual(Object.keys(report.readers).sort(), specialists.toSorted());
    for (const key of specialists) {
      const run = report.readers[key];
      assert.equal(run.rows, report.readers.socialite.rows);
      assert.deepEqual(run.expected, report.readers.socialite.expected);
      const sum = report.labels.reduce((total: number, _: unknown, i: number) => {
        const f1 = 2 * run.matched[i] / Math.max(1, run.expected[i] + run.predicted[i]);
        assert.equal(run.f1[i], f1, `Invalid label F1: ${key}, ${i}`);
        return total + f1;
      }, 0);
      assert(Math.abs(sum / report.labels.length - run.macro) < 1e-12, `Invalid macro F1: ${key}`);
    }
  }
  assert.equal(comments.labels.length, 28);
  assert.equal(comments.readers.socialite.rows, 5427);
  const mixed = await Bun.file("benchmarks/affect/mixed.json").json();
  assert.equal(mixed.test_sha256, sha(await Bun.file("benchmarks/affect/test.json").bytes()));
  assert.equal(mixed.rows, comments.readers.socialite.rows);
  assert.deepEqual(Object.keys(mixed.readers).sort(), specialists.toSorted());
  for (const key of specialists) {
    const { exact, extra, partial, missed, overcalled } = mixed.readers[key];
    assert([exact, extra, partial, missed, overcalled].every(n => Number.isInteger(n) && n >= 0));
    assert.equal(exact + extra + partial + missed, mixed.mixed);
    assert(exact <= comments.readers[key].exact && overcalled <= mixed.rows - mixed.mixed);
  }
  const reference = specialists.filter(key => key !== "socialite")
    .sort((a, b) => calibration[b].macro - calibration[a].macro)[0];
  assert(reference);
  const referenceName = models.get(reference);
  assert(referenceName);
  const local = comments.readers.socialite;
  const labelRows = comments.labels.map((label: unknown, i: number) => {
    assert(typeof label === "string" && /^[a-z]+$/.test(label));
    return `<tr><th scope="row">${label[0]?.toUpperCase()}${label.slice(1)}</th>`
      + `<td>${local.matched[i]}/${local.expected[i]}<small>${local.predicted[i] - local.matched[i]} extra</small></td>`
      + `<td>${(local.f1[i] * 100).toFixed(2)}</td><td>${(comments.readers[reference].f1[i] * 100).toFixed(2)}</td></tr>`;
  });
  const emotionRows = specialists.sort((a, b) => comments.readers[b].macro - comments.readers[a].macro)
    .map(key => {
      const name = models.get(key);
      assert(name);
      const broad = [transfer.readers[key], balanced[key]].map(r => (r.macro * 100).toFixed(2));
      return row(name, comments.readers[key].macro, "", broad, key === "socialite");
    });
  const groupRows = (macro: (key: string, rule: string) => number) => specialists
    .toSorted((a, b) => macro(b, "noisy_or") - macro(a, "noisy_or")).map(key => {
      const name = models.get(key);
      assert(name);
      const others = rules.slice(1).map(rule => (macro(key, rule) * 100).toFixed(2));
      return row(name, macro(key, "noisy_or"), "", others, key === "socialite");
    }).join("");
  const total = (numbers: number[]) => numbers.reduce((a, b) => a + b, 0);
  const sample = await Bun.file("benchmarks/affect/voices/comments.json").json();
  assert.equal(sample.source.panel, groups.previous);
  assert.equal(sample.source.cutoffs, combined.fit);
  assert.equal(sample.source.plan, sha(await Bun.file("training/comments.md").bytes()));
  assert.equal(sample.source.writer, sha(await Bun.file("benchmarks/affect/voices/comparison.json").bytes()));
  const perceived = await Bun.file("benchmarks/affect/voices/perceived.json").json();
  assert.equal(perceived.source.earlier, sha(await Bun.file("benchmarks/affect/voices/comments.json").bytes()));
  assert.equal(perceived.source.plan, sha(await Bun.file("training/perceived.md").bytes()));
  for (const key of ["panel", "cutoffs", "decoder"]) assert.equal(perceived.source[key], sample.source[key]);
  const methods = new Map([["question", "Writer, both orders"], ["first", "Writer, yes first"], ["reverse", "Writer, no first"]]);
  for (const key of specialists) {
    methods.set(`${key}/maximum`, `${models.get(key)}, maximum`);
    methods.set(`${key}/noisy_or`, `${models.get(key)}, combined`);
  }
  const sampleScores = sample.results;
  assert.deepEqual(Object.keys(sampleScores).sort(), [...methods.keys()].sort());
  const main = perceived.main.results, replay = perceived.replay.results;
  const variants = new Map([["question", "Speaker, both orders"], ["first", "Speaker, present first"],
    ["reverse", "Speaker, absent first"]]);
  const matrix = specialists.flatMap(key => rules.map(rule => `${key}/${rule}`));
  assert.deepEqual(Object.keys(main).sort(), [...variants.keys(), ...matrix].sort());
  assert.deepEqual(Object.keys(replay).sort(), [...Object.keys(main), "writer"].sort());
  assert.deepEqual(replay.writer, sampleScores.question);
  for (const key of matrix) if (key in sampleScores) assert.deepEqual(replay[key], sampleScores[key]);
  for (const [scores, count] of [[sampleScores, 256], [main, 384], [replay, 256]] as const) {
    for (const key of Object.keys(scores)) {
      const score = scores[key];
      assert.equal(score.rows, count);
      assert.deepEqual(score.expected, scores.question.expected);
      assert.equal(score.extra, total(score.predicted) - total(score.matched));
      assert.equal(score.missed, total(score.expected) - total(score.matched));
      const f1 = score.matched.map((n: number, i: number) => 2 * n / Math.max(1, score.expected[i] + score.predicted[i]));
      assert(f1.length === 5 && Math.abs(total(f1) / 5 - score.macro) < 1e-12);
    }
  }
  const sampleRows = (names: Map<string, string>, scores: typeof sampleScores) => [...names]
    .sort(([a], [b]) => scores[b].macro - scores[a].macro).map(([key, label]) => {
      const score = scores[key];
      return row(label, score.macro, "", [score.exact, score.extra, score.missed].map(String), key === "question");
    }).join("");
  const speakerMethods = new Map<string, string>([...variants, ["socialite/maximum", "Socialite, maximum"],
    ["socialite/noisy_or", "Socialite, combined"]]);
  const before = transfer.readers.socialite, after = balanced.socialite;
  const recovered = total(after.matched) - total(before.matched);
  const extras = total(after.predicted) - total(before.predicted) - recovered;
  const leads = specialists.filter(key => key !== "socialite" && groups.gaps[key].simultaneous[0] > 0);
  assert(leads.length === 6 && !leads.includes("vvg") && groups.gaps.vvg.simultaneous[1] > 0);
  const gaps = readers.filter(r => r.key !== "socialite").map(({ key, name, correct }) => {
    const f1 = comments.readers[key];
    const first = f1 ? gap(comments.gaps[key], comments.readers.socialite.macro - f1.macro) : "<td>Not run</td>";
    return `<tr><th scope="row">${name}</th>${first}`
      + gap(fiction.gaps[key], (fiction.readers.socialite.correct - correct) / messages.length) + "</tr>";
  });
  return { data, examples, fields: new Map([
    ["emotionRows", emotionRows.join("")], ["choiceRows", eightRows.join("")], ["emotionGaps", gaps.join("")],
    ["labelRows", labelRows.join("")], ["labelReference", referenceName],
    ["joyScore", bakery.scores.joy.toFixed(3)], ["joyCutoff", cutoff("joy").toFixed(3)],
    ["nervesScore", bakery.scores.nervousness.toFixed(3)], ["nervesCutoff", cutoff("nervousness").toFixed(3)],
    ["mixedTotal", mixed.mixed.toLocaleString("en-US")], ["mixedExact", mixed.readers.socialite.exact.toLocaleString("en-US")],
    ["mixedOther", (mixed.rows - mixed.mixed).toLocaleString("en-US")],
    ["mixedExtra", mixed.readers.socialite.overcalled.toLocaleString("en-US")],
    ["emotionBytes", weights.byteLength.toLocaleString("en-US")],
    ["groupBefore", (before.macro * 100).toFixed(2)], ["groupAfter", (after.macro * 100).toFixed(2)],
    ["groupRival", (balanced.vvg.macro * 100).toFixed(2)], ["groupRecovered", recovered.toLocaleString("en-US")],
    ["groupExtras", extras.toLocaleString("en-US")],
    ["groupRows", groupRows((key, rule) => grouped[key][rule].macro)],
    ["groupCombined", (grouped.socialite.noisy_or.macro * 100).toFixed(2)],
    ["sampleRows", sampleRows(methods, sampleScores)], ["sampleWriter", (sampleScores.question.macro * 100).toFixed(2)],
    ["sampleBefore", (sampleScores["socialite/maximum"].macro * 100).toFixed(2)],
    ["perceivedRows", sampleRows(speakerMethods, main)],
    ["speakerMatrix", groupRows((key, rule) => main[`${key}/${rule}`].macro)],
    ["speakerReplay", (replay.question.macro * 100).toFixed(2)], ["speakerScore", (main.question.macro * 100).toFixed(2)],
    ["transferCount", transfer.readers.socialite.rows.toLocaleString("en-US")],
    ["transferLabels", transfer.labels.join(", ")], ["subsetCount", subset.rows.toLocaleString("en-US")],
    ["choiceCorrect", String(examples.filter(r => r.matched).length)],
    ["calibratedRows", calibratedRows.map(r => r.html).join("")], ["fitCount", selection.rows.toLocaleString("en-US")],
    ["combinedChoices", String(stories.readers.combined.correct)],
    ["calibratedQuestion", String(stories.readers["balanced-qwen"].correct)],
    ["calibratedChoices", String(stories.readers["balanced-socialite"].correct)],
    ["combinedIndirect", String(stories.readers.combined.forms.indirect)],
    ["originalIndirect", String(fiction.readers.socialite.forms.indirect)],
    ["calibratedIndirect", String(stories.readers["balanced-qwen"].forms.indirect)],
    ["emotionF1", (comments.readers.socialite.macro * 100).toFixed(2)],
  ]) };
}
