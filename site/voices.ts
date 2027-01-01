const groups = ["anger", "fear", "joy", "sadness", "surprise"];
export const both = "Local 9B, both orders";
export const four = "Local 9B, four choices with cutoffs";
export const maximum = "Local 9B, maximum";

function answer(bits: unknown) {
  if (bits === null) return "No answer";
  if (typeof bits !== "string" || !/^[01]{5}$/.test(bits)) throw new Error("Incomplete set of feelings");
  return groups.filter((_, i) => bits[i] === "1").join(", ") || "None of the five";
}

export function voices(data: unknown, study: "voices" | "sharing" = "voices") {
  if (!data || typeof data !== "object" || !("messages" in data) || !Array.isArray(data.messages)
      || data.messages.length !== 80 || !("readers" in data) || !Array.isArray(data.readers)) {
    throw new Error("Incomplete writer pairs");
  }
  const sharing = study === "sharing";
  const schedule = "schedule" in data ? data.schedule : "";
  if (typeof schedule !== "string" || (sharing ? !/^[SMT]{80}$/.test(schedule) : schedule !== "")) {
    throw new Error("Unexpected writer study");
  }
  const readers = new Map<string, string[]>();
  for (const row of data.readers) {
    if (!row || typeof row.name !== "string" || !row.name || readers.has(row.name)
        || !Array.isArray(row.decisions) || row.decisions.length !== 160) throw new Error("Missing writer answers");
    readers.set(row.name, row.decisions.map(answer));
  }
  const primary = sharing ? four : both;
  const local = readers.get(primary);
  if (!local || !readers.has(maximum) || !readers.has(both)) throw new Error("Missing local writer comparison");
  readers.delete(primary);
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
    return { id, readings, mixed: fixed !== "none", change: schedule[i] };
  });
  // Both opening pairs were picked before scoring. Keep file order in the downloads.
  const first = sharing ? "A03" : "H08";
  pairs.sort((a, b) => Number(b.id === first) - Number(a.id === first));
  return { pairs, readers: [...readers.keys()], answers: readers, sharing };
}

export function voiceView(data: ReturnType<typeof voices>, group = "all", index = 0,
                          _expanded = false, against = data.readers[0]) {
  const other = data.answers.get(against);
  if (!other) throw new Error("Unknown writer comparison");
  const subset = data.pairs.filter(({ mixed, readings, change }) => {
    if (group === "mixed") return mixed;
    if (group === "none") return !mixed;
    if (group === "wrong") return readings.some(r => r.pick !== r.intended);
    return group === "all" || group === change;
  });
  const state = { group, against, sharing: data.sharing, available: !!subset.length, multiple: subset.length > 1 };
  if (!subset.length) return state;
  const page = (index % subset.length + subset.length) % subset.length;
  const pair = subset[page];
  const readings = pair.readings.map(({ text, intended, index, pick }) => ({
    text, intended, picks: [pick, other[index]].map((answer, i) => ({
      name: i ? against : data.sharing ? "Four choices" : "Both orders", answer, correct: answer === intended,
    })),
  }));
  return { ...state, id: pair.id, readings, position: `${page + 1} of ${subset.length}` };
}
