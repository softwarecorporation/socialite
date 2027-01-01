import { rate } from "./readings";

const names = new Map([
  ["socialite/full", "Socialite"], ["grounded/full", "Socialite + note"], ["first-9b/full", "First 9B reader"],
  ["reader/full", "Socialite v1"], ["mean/full", "Simpler model"],
  ["gemini-4-hydrogen", "Gemini 4 Hydrogen"], ["gemini-4-neon", "Gemini 4 Neon"],
  ["glm-5.3", "GLM 5.3"], ["gpt-6-luna", "GPT-6 Luna"], ["gpt-6.2-astra", "GPT-6.2 Astra"],
  ["haiku-5.5", "Claude Haiku 5.5"], ["kimi-k3.1-pro", "Kimi K3.1 Pro"],
  ["mimo-v2.6-pro", "MiMo V2.6 Pro"], ["opus-5.5", "Claude Opus 5.5"],
]);
export const additionalReaders = [
  { key: "deepseek-v4.1-flash", name: "DeepSeek V4.1 Flash" },
  { key: "grok-4.7", name: "Grok 4.7" },
  { key: "muse-wonder-1.0", name: "Muse Wonder" },
];
const checks = new Map([
  ["socialite/last", "Last turn only"], ["socialite/alone", "Reply alone"], ["socialite/intent", "Intent scores"],
  ["judge/native", "Qwen’s next letter"], ["judge/fitted", "Same prompt, trained classifier"],
]);

type Call = { group: string; previous: string; text: string; intent: "literal" | "joke" | "sarcasm" };

function validCall(value: unknown): value is Call {
  return !!value && typeof value === "object" && "group" in value && typeof value.group === "string"
    && "text" in value && typeof value.text === "string" && value.text.length > 0
    && "previous" in value && typeof value.previous === "string"
    && value.previous.split(" | ").length === 12
    && value.previous.split(" | ").every((line, i) => line.startsWith(i % 2 ? "B: " : "A: ") && line.length > 3)
    && "intent" in value && ["literal", "joke", "sarcasm"].some(intent => value.intent === intent);
}

export function calls(report: unknown, replay?: unknown) {
  if (!report || typeof report !== "object" || !("cases" in report) || !Array.isArray(report.cases)
      || !report.cases.every(validCall) || !("models" in report) || !report.models || typeof report.models !== "object"
      || !("split" in report) || typeof report.split !== "string"
      || !("primary" in report) || report.primary !== "socialite/full") throw new Error("Invalid call report");
  const cases = report.cases;
  const groups = [...Map.groupBy(cases.keys(), i => cases[i].group).values()];
  const paired = groups.length !== cases.length;
  const crossed = report.split === "replication/crossed";
  const gold = cases.map(c => c.intent === "literal" ? "S" : "J");
  const jokes = gold.filter(v => v === "J").length;
  const serious = cases.length - jokes;
  const ending = (i: number) => cases[i].previous.split(" | ").slice(-4).join(" | ");
  const switches = crossed ? groups.flatMap(g => [g.slice(0, 2), g.slice(2)]) : groups;
  if (crossed && (groups.length !== 48 || groups.some(([a, b, c, d, ...rest]) => d === undefined || rest.length
      || cases[a].previous !== cases[c].previous || cases[b].previous !== cases[d].previous
      || cases[a].text === cases[c].text || gold[a] === gold[c]))) throw new Error("Invalid reply swap");
  if (!jokes || !serious || paired && switches.some(([a, b, ...rest]) => rest.length || b === undefined
      || cases[a].text !== cases[b].text || cases[a].previous === cases[b].previous
      || ending(a) !== ending(b) || gold[a] === gold[b])) {
    throw new Error("Incomplete call test");
  }

  const ranks = [];
  const controls = [];
  const later = [];
  let added: object = {};
  if (replay !== undefined) {
    if (paired || !replay || typeof replay !== "object" || !("models" in replay)
        || !replay.models || typeof replay.models !== "object") throw new Error("Invalid call replay");
    added = replay.models;
  }
  const repeats = new Map<string, string[]>();
  for (const [key, run] of [...Object.entries(report.models), ...Object.entries(added)]) {
    const late = Object.hasOwn(added, key);
    if (late && Object.hasOwn(report.models, key)) throw new Error(`Duplicate replay: ${key}`);
    const name = late ? additionalReaders.find(r => r.key === key)?.name ?? (key.startsWith("gemini-") && names.get(key))
      : names.get(key) ?? checks.get(key);
    if (late && !name) throw new Error(`Unknown replay reader: ${key}`);
    const repeat = /^(socialite|grounded)\/seed-4[3-6]$/.exec(key);
    if (!name && !repeat && key.includes("/")) continue; // Extra CPU controls are download-only.
    const record: unknown = run;
    if (!record || typeof record !== "object" || !("decisions" in record) || !("jokes_caught" in record)
        || !("serious_correct" in record) || !("balanced" in record)) throw new Error(`Invalid run: ${key}`);
    const answers = record.decisions;
    if (typeof answers !== "string" || answers.length !== cases.length || /[^JS]/.test(answers)) {
      throw new Error(`Missing answers: ${key}`);
    }
    if (repeat) {
      const original = `${repeat[1]}/full`;
      repeats.set(original, [...(repeats.get(original) ?? []), answers]);
      continue;
    }
    if (!name) throw new Error(`Unknown external reader: ${key}`);
    const right = gold.map((target, i) => target === answers[i]);
    const caught = right.filter((r, i) => r && gold[i] === "J").length;
    const direct = right.filter((r, i) => r && gold[i] === "S").length;
    const both = paired ? switches.filter(([a, b]) => right[a] && right[b]).length : 0;
    const complete = crossed ? groups.filter(g => g.every(i => right[i])).length : 0;
    const constant = crossed ? groups.filter(g => g.every(i => answers[i] === answers[g[0]])).length : 0;
    const average = (caught / jokes + direct / serious) / 2;
    if (record.jokes_caught !== caught || record.serious_correct !== direct || record.balanced !== average
        || crossed && (!("crossed_all_four" in record) || record.crossed_all_four !== complete)
        || crossed && (!("constant_grids" in record) || record.constant_grids !== constant)
        || paired && (!("both_correct" in record) || record.both_correct !== both)) {
      throw new Error(`Scores disagree with decisions: ${key}`);
    }
    let confidence: number[] | undefined;
    let ordered: number | undefined;
    if ("playful_probability" in record) {
      const play = record.playful_probability;
      if (!Array.isArray(play) || play.length !== cases.length) throw new Error(`Missing probabilities: ${key}`);
      confidence = play.map((p: unknown, i) => {
        if (typeof p !== "number" || !Number.isFinite(p) || p < 0 || p > 1 || (p > 0.5) !== (answers[i] === "J")) {
          throw new Error(`Invalid probability for ${key} on call ${i + 1}`);
        }
        return Math.max(p, 1 - p);
      });
      // Comparing two probabilities is easier than deciding each call in isolation.
      if (paired) ordered = switches.filter(([a, b]) => gold[a] === "J" ? play[a] > play[b] : play[b] > play[a]).length;
    }
    const row = { key, name, answers, caught, direct, both, complete, constant, average, confidence, ordered };
    if (late) later.push({ ...row, name: `${name} (replay)` });
    else if (checks.has(key)) controls.push(row);
    else ranks.push(row);
  }
  if (controls.length !== checks.size) throw new Error("Missing reader in the comparison");
  const fresh = report.split.startsWith("replication/");
  const byKey = new Map(ranks.map(row => [row.key, row]));
  for (const key of names.keys()) {
    const expected = key.includes("/") || !fresh || (!paired && !key.startsWith("gemini-"));
    if (byKey.has(key) !== expected) throw new Error(`Unexpected coverage for ${key} on ${report.split}`);
  }
  const local = (key: string) => {
    const reader = byKey.get(key);
    const fits = repeats.get(key);
    if (!reader?.confidence || fits?.length !== 4) throw new Error(`Missing probabilities or fits for ${key}`);
    const persistent = gold.map((target, i) => reader.answers[i] !== target && fits.every(run => run[i] !== target));
    return { ...reader, persistent, confidence: reader.confidence };
  };
  const primary = local("socialite/full");
  const note = local("grounded/full");
  ranks.sort((a, b) => b.average - a.average || a.name.localeCompare(b.name, "en"));
  const test = crossed ? "crossed" : (fresh ? "" : "first-") + (paired ? "history" : "calls");
  return { test, cases, groups, fresh, paired, crossed, gold, jokes, serious, ranks, later, controls, primary, note };
}

type Calls = ReturnType<typeof calls>;

export function firstCall(report: Calls) {
  const leader = report.ranks.find(r => !r.key.includes("/"));
  return { note: false, against: leader?.key ?? "first-9b/full", filter: "all", index: 0, swapped: false };
}

export function conversation(report: Calls, selection: ReturnType<typeof firstCall>) {
  const { cases, gold, groups } = report;
  const primary = selection.note ? report.note : report.primary;
  const readers = [...report.ranks, ...report.later];
  const other = [...readers, ...report.controls].find(r => r.key === selection.against);
  if (!other || primary.key === other.key) throw new Error("Unknown comparison");
  const counts = { both: 0, neither: 0, gains: 0, losses: 0 };
  const outcomes = gold.map((answer, i) => {
    const us = primary.answers[i] === answer;
    const them = other.answers[i] === answer;
    const outcome = us ? (them ? "both" : "gains") : (them ? "losses" : "neither");
    counts[outcome]++;
    return outcome;
  });
  const matches = (i: number) => {
    switch (selection.filter) {
      case "all": return true;
      case "different": return primary.answers[i] !== other.answers[i];
      case "misses": return primary.answers[i] !== gold[i];
      case "persistent": return primary.persistent[i];
      default: return outcomes[i] === selection.filter;
    }
  };
  const visible = groups.filter(group => group.some(matches));
  const count = visible.length;
  const i = count ? (selection.index % count + count) % count : 0;
  const scene = visible[i] ?? [];
  // Open on a matching reply, then let the reader compare it to the alternative.
  const second = report.crossed && (selection.swapped !== (scene.findIndex(matches) >= 2));
  const group = second ? scene.slice(2) : scene.slice(0, 2);
  const scripts = group.map(n => cases[n].previous.split(" | "));
  const label = (code: string) => code === "J" ? "Playful" : "Serious";
  return {
    ...counts, reader: primary.name, opponent: other.name, total: cases.length,
    available: !!count, multiple: count > 1, position: `${i + 1} of ${count}`,
    paired: report.paired, crossed: report.crossed, reply: second ? 2 : 1,
    target: cases[group[0]]?.text,
    readings: group.map((n, side) => ({
      number: String(n + 1).padStart(3, "0"),
      url: `?test=${report.test}&call=${n + 1}&against=${encodeURIComponent(other.key)}${selection.note ? "&reader=note" : ""}#call-controls`,
      lines: scripts[side].map((line, turn) => ({
        speaker: line[0], text: line.slice(3), changed: report.paired && line !== scripts[1 - side][turn],
      })),
      writer: gold[n] === "S" ? "Serious" : `Playful (${cases[n].intent})`,
      socialite: label(primary.answers[n]), right: primary.answers[n] === gold[n],
      reader: primary.name, confidence: rate(primary.confidence[n], 1),
      opponent: other.name, correct: other.answers[n] === gold[n],
      choice: label(other.answers[n]) + (other.confidence ? ` (${rate(other.confidence[n], 1)})` : ""),
      answers: ["J", "S"].map(code => {
        const votes = readers.filter(row => row.answers[n] === code).map(row => row.name);
        return { choice: label(code), count: votes.length, names: votes.join(", ") };
      }).filter(answer => answer.count),
    })),
  };
}
