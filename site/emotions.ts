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
    return { text, label, form, choice: choice(primary), matched: choice(primary) === label, answers };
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
