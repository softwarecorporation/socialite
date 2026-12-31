import assert from "node:assert/strict";
import { emotions } from "./emotions";
import { exchanges } from "./signals";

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
  return { data, fields: new Map([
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
  for (const report of [comments, transfer]) {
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
      return row(name, comments.readers[key].macro, "", [(transfer.readers[key].macro * 100).toFixed(2)], key === "socialite");
    });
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
