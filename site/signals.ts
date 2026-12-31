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

function people(row: Passage) {
  return row.expected === "-" ? 0 : new Set(row.expected.split(";").map(label => label.split(":")[1])).size;
}

type Claim = [Finding["kind"], string, Finding["basis"], string, string];
type Other = { name: string; missed: boolean; flagged: boolean | null; claims: Claim[] | null };

function other(value: unknown): value is Other {
  return typeof value === "object" && value !== null
    && "name" in value && typeof value.name === "string" && value.name.length > 0
    && "missed" in value && typeof value.missed === "boolean"
    && "flagged" in value && (value.flagged === null || typeof value.flagged === "boolean")
    && "claims" in value && (value.claims === null ? value.missed : Array.isArray(value.claims)
      && value.claims.every(c => Array.isArray(c) && c.length === 5 && c.every(s => typeof s === "string" && s.trim())
        && Object.hasOwn(labels, c[0]) && (c[2] === "stated" || c[2] === "implied")));
}

export function exchanges(data: unknown) {
  const rows = passages(data).map(row => {
    if (row.development || !("flagged" in row) || typeof row.flagged !== "boolean"
        || !("others" in row) || !Array.isArray(row.others) || !row.others.every(other)) {
      throw new Error("Missing comparison readings");
    }
    const others = row.others;
    if (others.length !== 8 || new Set(others.map(r => r.name)).size !== 8
        || others[0].name !== "Original Socialite" || others.some((r, i) => (r.flagged === null) !== (i > 0)
          || r.claims?.some(c => !row.text.includes(c[3])))) {
      throw new Error(`Incomplete or ungrounded comparison in ${row.id}`);
    }
    return { ...row, flagged: row.flagged, others };
  });
  const groups = [...Map.groupBy(rows, row => row.text).values()];
  if (rows.length !== 160 || new Set(rows.map(row => row.id)).size !== rows.length
      || groups.length !== 120 || groups.some(group => group.length > 2)) {
    throw new Error("Incomplete exchange comparison");
  }
  return rows;
}

type Exchange = ReturnType<typeof exchanges>[number];

function paired(rows: Passage[]) {
  return [...Map.groupBy(rows, row => row.text).values()].filter(group => group.length === 2);
}

export function passageView(rows: Passage[], group = "people", index = 0) {
  const subset = rows.filter(row => {
    if (group === "teacher") return row.development;
    if (row.development) return false;
    if (group === "people") return people(row) > 1;
    if (group === "misses") return row.missed;
    if (group === "implied") return row.expected.includes(":implied:");
    return true;
  });
  if (group === "people") subset.sort((a, b) => people(b) - people(a));
  const pages = group === "pairs" ? paired(subset) : subset.map(row => [row]);
  return show(pages, group, index);
}

export function signalView(data: { first: Passage[]; revised: Exchange[] }, group = "people", index = 0, expanded = false) {
  const { first, revised } = data;
  if (!["switches", "revised", "flagged", "changes"].includes(group)) return passageView(first, group, index);
  const subset = revised.filter(row => {
    if (group === "flagged") return row.flagged;
    if (group === "changes") return row.others[0].missed !== row.missed;
    return true;
  });
  const pages = group === "switches" ? paired(subset) : subset.map(row => [row]);
  return { ...show(pages, group, index), comparison: true, expanded };
}

function show(pages: (Passage | Exchange)[][], group: string, index: number) {
  if (!pages.length) return { group, available: false, multiple: false };
  const i = (index % pages.length + pages.length) % pages.length;
  const page = pages[i];
  return {
    group, available: true, multiple: pages.length > 1, position: `${i + 1} of ${pages.length}`,
    text: page[0].text, previous: page.length === 1 ? page[0].previous : "",
    readings: page.map(row => ({
      before: page.length > 1 ? row.previous : "",
      found: row.signals.length > 0, missed: row.missed,
      flagged: "flagged" in row && row.flagged,
      original: "others" in row ? (row.others[0].missed ? "Original reader missed." : "Original reader matched.") : "",
      others: "others" in row ? row.others.map(r => ({
        name: r.name, missed: r.missed, flagged: r.flagged, found: !!r.claims?.length,
        empty: r.claims === null ? "Abstained: the answer failed the evidence or format check." : "No current signals.",
        claims: r.claims?.map(([kind, person, basis, evidence, reading]) => ({
          description: `${person === "speaker" ? "Speaker" : person}, ${basis} ${kind}: ${reading}`,
          quote: `“${evidence}”`,
        })) ?? [],
      })) : [],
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
