const groups = ["anger", "fear", "joy", "sadness", "surprise"];
const both = "Local 9B, both orders";

function answer(bits: unknown) {
  if (bits === null) return "No answer";
  if (typeof bits !== "string" || !/^[01]{5}$/.test(bits)) throw new Error("Incomplete set of feelings");
  return groups.filter((_, i) => bits[i] === "1").join(", ") || "None of the five";
}

export function voices(data: unknown) {
  if (!data || typeof data !== "object" || !("messages" in data) || !Array.isArray(data.messages)
      || data.messages.length !== 80 || !("readers" in data) || !Array.isArray(data.readers)) {
    throw new Error("Incomplete writer pairs");
  }
  const readers = new Map<string, string[]>();
  for (const row of data.readers) {
    if (!row || typeof row.name !== "string" || !row.name || readers.has(row.name)
        || !Array.isArray(row.decisions) || row.decisions.length !== 160) throw new Error("Missing writer answers");
    readers.set(row.name, row.decisions.map(answer));
  }
  const local = readers.get(both);
  if (!local || !readers.has("Local 9B, maximum")) throw new Error("Missing local writer comparison");
  readers.delete(both);
  const pairs = data.messages.map((row: unknown, i) => {
    if (!Array.isArray(row) || row.length !== 5 || !row.every((s): s is string => typeof s === "string" && !!s.trim())
        || row[0] !== `${"ABCDEFGH"[Math.floor(i / 10)]}${String(1 + i % 10).padStart(2, "0")}`) {
      throw new Error("Missing writer pair");
    }
    const [id, fixed, added, before, after] = row;
    if (!(fixed === "none" || groups.includes(fixed)) || !groups.includes(added) || added === fixed || before === after) {
      throw new Error("Invalid change of feeling");
    }
    const readings = [before, after].map((text, j) => {
      const labels = groups.filter(s => s === fixed || (j === 1 && s === added));
      const index = i * 2 + j;
      return { text, intended: labels.join(", ") || "None of the five", index, pick: local[index] };
    });
    return { id, readings, mixed: fixed !== "none" };
  });
  // Start on the radio play, chosen before any answers came in. Preserve the source order in the download.
  pairs.sort((a, b) => Number(b.id === "H08") - Number(a.id === "H08"));
  return { pairs, readers: [...readers.keys()], answers: readers };
}

export function voiceView(data: ReturnType<typeof voices>, group = "all", index = 0,
                          _expanded = false, against = "Local 9B, maximum") {
  const other = data.answers.get(against);
  if (!other) throw new Error("Unknown writer comparison");
  const subset = data.pairs.filter(({ mixed, readings }) => {
    if (group === "mixed") return mixed;
    if (group === "none") return !mixed;
    if (group === "wrong") return readings.some(r => r.pick !== r.intended);
    return group === "all";
  });
  const state = { group, against, available: !!subset.length, multiple: subset.length > 1 };
  if (!subset.length) return state;
  const page = (index % subset.length + subset.length) % subset.length;
  const pair = subset[page];
  const readings = pair.readings.map(({ text, intended, index, pick }) => ({
    text, intended, picks: [pick, other[index]].map((answer, i) => ({
      name: i ? against : "Both orders", answer, correct: answer === intended,
    })),
  }));
  return { ...state, id: pair.id, readings, position: `${page + 1} of ${subset.length}` };
}
