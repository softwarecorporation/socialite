const labels = ["Wants to", "Would rather not", "Unclear"];

export function choices(data: unknown) {
  if (!data || typeof data !== "object" || !("situations" in data) || !Array.isArray(data.situations)
      || data.situations.length !== 48 || !("readers" in data) || !Array.isArray(data.readers)) {
    throw new Error("Incomplete choice comparison");
  }
  const answers = new Map<string, number[]>();
  for (const reader of data.readers) {
    if (!reader || typeof reader.name !== "string" || !reader.name || answers.has(reader.name)
        || !Array.isArray(reader.decisions) || reader.decisions.length !== 144
        || !reader.decisions.every((v: unknown) => v === -1 || v === 0 || v === 1 || v === 2)) {
      throw new Error("Invalid preference answers");
    }
    answers.set(reader.name, reader.decisions);
  }
  const local = answers.get("Local 9B, evidence check");
  if (!local || answers.size < 2) throw new Error("Missing preference reader");
  answers.delete("Local 9B, evidence check");
  const cases = data.situations.map((row: unknown, i) => {
    if (!Array.isArray(row) || row.length !== 7 || !row.every((s): s is string => typeof s === "string" && !!s.trim())
        || row[0] !== `${"ABCDEFGH"[Math.floor(i / 6)]}0${i % 6 + 1}`) throw new Error("Invalid preference situation");
    const [id, person, goal, option, ...texts] = row;
    // Show shared sentences once, without dropping a word from any version.
    let opening = "";
    for (const sentence of texts[0].split(". ").slice(0, -1)) {
      const next = opening + sentence + ". ";
      if (!texts.every(text => text.startsWith(next))) break;
      opening = next;
    }
    const versions = texts.map((text, j) => ({ text: text.slice(opening.length), index: i * 3 + j, pick: local[i * 3 + j] }));
    return { id, person, goal, option, opening, versions };
  });
  // The study picked the night market before collecting answers.
  cases.sort((a, b) => Number(b.id === "G05") - Number(a.id === "G05"));
  return { cases, answers, readers: [...answers.keys()] };
}

export function choiceView(data: ReturnType<typeof choices>, group = "all", index = 0,
                           _expanded = false, against = data.readers[0]) {
  const other = data.answers.get(against);
  if (!other) throw new Error("Unknown comparison reader");
  const subset = data.cases.filter(({ versions }) => versions.some(({ pick }, j) => {
    if (group === "guess") return j === 2 && (pick === 0 || pick === 1);
    if (group === "miss") return j !== 2 && pick === 2;
    return group === "all" || pick !== j;
  }));
  const state = { group, against, available: !!subset.length, multiple: subset.length > 1 };
  if (!subset.length) return state;
  const page = (index % subset.length + subset.length) % subset.length;
  const { id, person, goal, option, opening, versions } = subset[page];
  const readings = versions.map(({ text, index, pick }, j) => ({
    text, intended: labels[j],
    picks: [pick, other[index]].map((v, k) => ({
      name: k ? against : "Evidence check", answer: labels[v] ?? "No answer", correct: v === j,
    })),
  }));
  return { ...state, id, person, goal, option, opening, readings, position: `${page + 1} of ${subset.length}` };
}
