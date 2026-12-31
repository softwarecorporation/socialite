type Message = { text: string; label: string; form: string };
type Reader = { name: string; decisions: string };

function message(row: unknown): row is Message {
  return !!row && typeof row === "object" && "text" in row && typeof row.text === "string" && row.text.length > 0
    && "label" in row && typeof row.label === "string" && "form" in row && typeof row.form === "string"
    && ["indirect", "contrast", "direct", "casual"].includes(row.form);
}

function reader(row: unknown): row is Reader {
  return !!row && typeof row === "object" && "name" in row && typeof row.name === "string" && row.name.length > 0
    && "decisions" in row && typeof row.decisions === "string" && /^[A-H]+$/.test(row.decisions);
}

export function emotions(data: unknown) {
  if (!data || typeof data !== "object" || !("messages" in data) || !Array.isArray(data.messages)
      || !data.messages.length || !data.messages.every(message) || !("readers" in data) || !Array.isArray(data.readers)
      || !data.readers.every(reader) || !("labels" in data) || !Array.isArray(data.labels)
      || !data.labels.every((s: unknown): s is string => typeof s === "string" && !!s)) {
    throw new Error("Invalid emotion examples");
  }
  const { messages, labels, readers } = data;
  const primary = readers.find(r => r.name === "Socialite");
  if (!primary || labels.length !== 8 || new Set(labels).size !== 8 || readers.length < 2
      || new Set(readers.map(r => r.name)).size !== readers.length
      || readers.some(r => r.decisions.length !== messages.length)) throw new Error("Incomplete emotion comparison");
  return messages.map(({ text, label, form }, i) => {
    if (!labels.includes(label)) throw new Error("Unknown writer label");
    const choice = (r: Reader) => labels[r.decisions.charCodeAt(i) - 65];
    const answers = [...Map.groupBy(readers, choice)].map(([label, group]) => ({
      label, count: group.length, names: group.map(r => r.name).join(", "),
    })).sort((a, b) => b.count - a.count);
    const picks = new Map(readers.map(r => [r.name, choice(r)]));
    return { text, label, form, choice: choice(primary), matched: choice(primary) === label, answers, picks };
  });
}

export function emotionView(rows: ReturnType<typeof emotions>, group = "all", index = 0) {
  const subset = rows.filter(row => {
    if (group === "missed") return !row.matched;
    if (group === "split") return row.answers.length > 1;
    return group === "all" || row.form === group;
  });
  if (!subset.length) return { group, available: false, multiple: false };
  const i = (index % subset.length + subset.length) % subset.length;
  return { ...subset[i], group, available: true, multiple: subset.length > 1, position: `${i + 1} of ${subset.length}` };
}

export const writerModel = "Socialite, writer test";

export function reactions(data: unknown) {
  const rows = emotions(data);
  if (!data || typeof data !== "object" || !("pairs" in data) || !Array.isArray(data.pairs)
      || rows.length !== 256 || !rows[0].picks.has(writerModel) || data.pairs.length !== 64) {
    throw new Error("Incomplete writer comparison");
  }
  const used = new Set<number>();
  const pairs = data.pairs.map((pair: unknown) => {
    if (!Array.isArray(pair) || pair.length !== 2 || !pair.every((n): n is number =>
        Number.isInteger(n) && n >= 0 && n < rows.length && !used.has(n))
        || rows[pair[0]].label === rows[pair[1]].label) throw new Error("Invalid reaction swap");
    pair.forEach(n => used.add(n));
    return pair.map(n => rows[n]);
  });
  const singles = rows.filter((_, i) => !used.has(i)).map(r => [r]);
  const readers = [...rows[0].picks.keys()].filter(name => name !== writerModel);
  return { pairs, singles, readers };
}

export function reactionView(data: ReturnType<typeof reactions>, group = "swaps", index = 0,
                             expanded = false, against = "Socialite") {
  const { pairs, singles } = data;
  const subset = group === "singles" ? singles : pairs.filter(pair => {
    const first = pair.every(r => r.picks.get(writerModel) === r.label);
    const second = pair.every(r => r.picks.get(against) === r.label);
    if (group === "gains") return first && !second;
    if (group === "losses") return !first && second;
    if (group === "misses") return !first;
    return group === "swaps";
  });
  const state = { group, against, expanded, available: !!subset.length, multiple: subset.length > 1 };
  if (!subset.length) return state;
  const i = (index % subset.length + subset.length) % subset.length;
  const readings = subset[i].map(({ text, label, picks, answers }) => {
    const choice = picks.get(writerModel), other = picks.get(against);
    return { text, label, choice, other, answers, matched: choice === label, correct: other === label };
  });
  return { ...state, readings, position: `${i + 1} of ${subset.length}` };
}
