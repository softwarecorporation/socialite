const labels = { emotion: "Emotion", want: "Want", need: "Need" };

type Finding = {
  kind: keyof typeof labels;
  person: string;
  basis: "stated" | "implied";
  reading: string;
  evidence: string;
  start: number;
  end: number;
};

type Passage = {
  id: string;
  development: boolean;
  previous: string;
  text: string;
  expected: string;
  missed: boolean;
  status: "ok" | "abstained";
  signals: Finding[];
};

function finding(value: unknown): value is Finding {
  return typeof value === "object" && value !== null
    && "kind" in value && typeof value.kind === "string" && Object.hasOwn(labels, value.kind)
    && "person" in value && typeof value.person === "string"
    && "basis" in value && (value.basis === "stated" || value.basis === "implied")
    && "reading" in value && typeof value.reading === "string"
    && "evidence" in value && typeof value.evidence === "string" && value.evidence.length > 0
    && "start" in value && typeof value.start === "number" && Number.isInteger(value.start)
    && "end" in value && typeof value.end === "number" && Number.isInteger(value.end);
}

function passage(value: unknown): value is Passage {
  return typeof value === "object" && value !== null
    && "id" in value && typeof value.id === "string"
    && "development" in value && typeof value.development === "boolean"
    && "previous" in value && typeof value.previous === "string"
    && "text" in value && typeof value.text === "string"
    && "expected" in value && typeof value.expected === "string"
    && "missed" in value && typeof value.missed === "boolean"
    && "status" in value && (value.status === "ok" || value.status === "abstained")
    && "signals" in value && Array.isArray(value.signals) && value.signals.every(finding);
}

export function passages(data: unknown) {
  if (!Array.isArray(data) || !data.length || !data.every(passage)) throw new Error("Invalid signal data");
  for (const row of data) {
    // Python offsets count Unicode code points, not UTF-16 code units.
    const chars = Array.from(row.text);
    if (row.status === "abstained" && row.signals.length) throw new Error("Unexpected partial result");
    for (const signal of row.signals) {
      if (signal.start < 0 || signal.end > chars.length || chars.slice(signal.start, signal.end).join("") !== signal.evidence) {
        throw new Error(`Missing evidence in ${row.id}`);
      }
    }
  }
  return data;
}

export function passageView(rows: Passage[], group = "teacher", index = 0) {
  const subset = rows.filter(row => {
    if (group === "teacher") return row.development;
    if (row.development) return false;
    if (group === "misses") return row.missed;
    if (group === "implied") return row.expected.includes(":implied:");
    if (group === "pairs") return Boolean(row.previous);
    return true;
  });
  const pages = group === "pairs" ? [...Map.groupBy(subset, row => row.text).values()] : subset.map(row => [row]);
  if (!pages.length) return { group, available: false, multiple: false };
  const i = (index % pages.length + pages.length) % pages.length;
  const page = pages[i];
  return {
    group, available: true, multiple: pages.length > 1, position: `${i + 1} of ${pages.length}`,
    text: page[0].text, previous: page.length === 1 ? page[0].previous : "",
    readings: page.map(row => ({
      before: page.length > 1 ? row.previous : "",
      found: row.signals.length > 0, missed: row.missed,
      items: row.signals.map(item => ({
        ...item, label: labels[item.kind], owner: item.person === "speaker" ? "Speaker" : item.person,
      })),
      expected: row.expected === "-" ? "no current signals" : row.expected.split(";").map(label => {
        const [kind, owner, basis, cue] = label.split(":");
        return `${owner}, ${basis} ${kind}: “${cue}”`;
      }).join("; "),
      outcome: row.status === "abstained" ? "Socialite couldn’t verify its answer." : "No current feeling, want or need detected.",
      credit: row.development ? "Development example. Not counted in the test." : "Matches the writer’s labels and evidence.",
    })),
  };
}
