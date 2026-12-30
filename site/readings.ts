const names = {
  literal: "Literal", joke: "Joke", sarcasm: "Sarcasm", indirect: "Indirect",
  figurative: "Figurative", reported: "Reported", hypothetical: "Hypothetical",
  past: "Past", retraction: "Retraction", uncertain: "Uncertain", emotion: "Emotion",
};
const choices = { ...names, unknown: "Undecided" };

type Meaning = keyof typeof names;
type Choice = keyof typeof choices;
type Reading = {
  group: string;
  previous: string;
  text: string;
  intent: Meaning;
  prediction: Choice;
  alone: Choice;
  reference: Choice;
  original: Choice;
};

function meaning(value: unknown): value is Meaning {
  return typeof value === "string" && Object.hasOwn(names, value);
}

function choice(value: unknown): value is Choice {
  return value === "unknown" || meaning(value);
}

function reading(value: unknown): value is Reading {
  return typeof value === "object" && value !== null
    && "group" in value && typeof value.group === "string"
    && "previous" in value && typeof value.previous === "string"
    && "text" in value && typeof value.text === "string"
    && "intent" in value && meaning(value.intent)
    && "prediction" in value && choice(value.prediction)
    && "alone" in value && choice(value.alone)
    && "reference" in value && choice(value.reference)
    && "original" in value && choice(value.original);
}

export function results(data: unknown) {
  if (!data || typeof data !== "object" || !("cases" in data) || !Array.isArray(data.cases)
      || !data.cases.length || !data.cases.every(reading)) throw new Error("Invalid readings");
  const cases = data.cases;
  const groups = Map.groupBy(cases, r => r.group);
  // A crossed scenario contains two different replies, each with two readings.
  const pairs = [...groups.values()].flatMap(group => [...Map.groupBy(group, r => r.text).values()])
    .filter(([first, second, third]) => second && !third && first.intent !== second.intent);
  if (!pairs.length || pairs.some(([a, b]) => a.alone !== b.alone)) {
    throw new Error("Expected identical reply-only decisions for each pair");
  }
  const summary = (mode: "prediction" | "alone" | "reference" | "original") => ({
    correct: cases.filter(r => r[mode] === r.intent).length,
    solved: pairs.filter(pair => pair.every(r => r[mode] === r.intent)).length,
    undecided: cases.filter(r => r[mode] === "unknown").length,
    falseLiteral: cases.filter(r => r[mode] === "literal" && r.intent !== "literal").length,
  });
  const bars = [...Map.groupBy(cases, r => r.intent)].map(([intent, rows]) => ({
    name: names[intent],
    rows: rows.length,
    right: rows.filter(r => r.prediction === intent).length,
    alone: rows.filter(r => r.alone === intent).length,
    control: rows.filter(r => r.reference === intent).length,
    prior: rows.filter(r => r.original === intent).length,
  })).sort((a, b) => b.right / b.rows - a.right / a.rows);
  const answered = cases.filter(r => r.previous && r.prediction !== "unknown" && r.alone !== "unknown");
  return {
    pairs, bars, total: cases.length, notes: cases.filter(r => !r.previous).length,
    full: summary("prediction"), alone: summary("alone"), control: summary("reference"), prior: summary("original"),
    fromAbstention: cases.filter(r => r.alone === "unknown" && r.prediction === r.intent).length,
    answered: answered.length,
    rightWith: answered.filter(r => r.prediction === r.intent).length,
    rightWithout: answered.filter(r => r.alone === r.intent).length,
  };
}

export type Benchmark = ReturnType<typeof results>;

export function rate(right: number, count: number) {
  return `${(100 * right / count).toFixed(1)}%`;
}

export function chart(report: Benchmark) {
  const bars = report.bars.map(b => ({
    ...b, fullLabel: rate(b.right, b.rows), aloneLabel: rate(b.alone, b.rows),
    controlLabel: rate(b.control, b.rows), priorLabel: rate(b.prior, b.rows),
  }));
  return {
    bars, total: rate(report.full.correct, report.total), alone: rate(report.alone.correct, report.total),
    control: rate(report.control.correct, report.total), prior: rate(report.prior.correct, report.total),
  };
}

export type Baseline = "alone" | "control" | "prior";

export function detail(bar: Benchmark["bars"][number], comparison: Baseline | false) {
  if (comparison === "control" || comparison === "prior") {
    const name = comparison === "prior" ? "Socialite v1" : "The simpler model";
    return `${bar.name}: Socialite got ${bar.right} of ${bar.rows} right. ${name} got ${bar[comparison]}.`;
  }
  const full = `${bar.name}: ${bar.right} of ${bar.rows} correct with context`;
  return comparison ? `${full}, ${bar.alone} of ${bar.rows} with the reply alone.` : `${full}.`;
}

export const initial = { meaning: "all", misses: false, different: false, index: 0 };

export function example(pairs: Benchmark["pairs"], filters: typeof initial) {
  const visible = pairs.filter(pair => (filters.meaning === "all" || pair.some(r => r.intent === filters.meaning))
    && (!filters.misses || pair.some(r => r.intent !== r.prediction))
    && (!filters.different || pair.some(r => r.reference !== r.prediction || r.original !== r.prediction)));
  const count = visible.length;
  const index = count ? (filters.index % count + count) % count : 0;
  const pair = visible[index];
  return {
    ...filters, available: count > 0, multiple: count > 1, position: `${index + 1} of ${count}`,
    text: pair?.[0].text,
    alone: pair && choices[pair[0].alone],
    readings: pair?.map(r => ({
      previous: r.previous, intended: names[r.intent], correct: r.intent === r.prediction,
      choice: choices[r.prediction], control: choices[r.reference], controlCorrect: r.intent === r.reference,
      prior: choices[r.original], priorCorrect: r.intent === r.original,
    })),
  };
}
