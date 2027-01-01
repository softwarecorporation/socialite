export const firstReading = "Local 9B";

const feelings = new Set(["relief", "gratitude", "pride", "worry", "disappointment", "anger"]);
const letters = ["a", "b", "c", "d"];

function answer(value: unknown): value is [string | null, string | null] {
  return Array.isArray(value) && value.length === 2 && (value[0] === null || feelings.has(value[0]))
    && (value[1] === null || letters.includes(value[1]));
}

export function stakes(data: unknown) {
  if (!data || typeof data !== "object" || !("stories" in data) || !Array.isArray(data.stories)
      || data.stories.length !== 48 || !("readers" in data) || !Array.isArray(data.readers)) {
    throw new Error("Incomplete story comparison");
  }
  const readers = data.readers.map((reader: unknown) => {
    if (!reader || typeof reader !== "object" || !("name" in reader) || typeof reader.name !== "string"
        || !reader.name || !("decisions" in reader) || !Array.isArray(reader.decisions)
        || reader.decisions.length !== 96 || !reader.decisions.every(answer)) throw new Error("Invalid story answers");
    return { name: reader.name, decisions: reader.decisions };
  });
  const names = readers.map(r => r.name);
  if (names.length < 2 || !names.includes(firstReading) || new Set(names).size !== names.length) {
    throw new Error("Incomplete story readers");
  }
  const pairs = data.stories.map((story: unknown, i) => {
    if (!story || typeof story !== "object" || !("id" in story) || typeof story.id !== "string"
        || !("ending" in story) || typeof story.ending !== "string" || !story.ending
        || !("events" in story) || !Array.isArray(story.events) || story.events.length !== 4
        || !story.events.every((s: unknown): s is string => typeof s === "string" && !!s)
        || new Set(story.events).size !== 4 || !("versions" in story) || !Array.isArray(story.versions)
        || story.versions.length !== 2) throw new Error("Invalid story");
    const { id, ending, events } = story;
    const versions = story.versions.map((version: unknown, side) => {
      if (!version || typeof version !== "object" || !("opening" in version) || typeof version.opening !== "string"
          || !version.opening || !("key" in version) || !answer(version.key) || !version.key[0] || !version.key[1]) {
        throw new Error("Invalid story opening or key");
      }
      const [feeling, cause] = version.key;
      const picks = readers.map(({ name, decisions }) => {
        const [emotion, event] = decisions[2 * i + side];
        return { name, feeling: emotion ?? "No answer", event: event ? events[letters.indexOf(event)] : "No answer",
          feelingRight: emotion === feeling, causeRight: event === cause, correct: emotion === feeling && event === cause };
      });
      return { opening: version.opening, feeling, event: events[letters.indexOf(cause)], picks };
    });
    const [a, b] = versions;
    if (a.opening === b.opening || a.feeling === b.feeling && a.event === b.event) throw new Error("Unchanged story pair");
    const change = a.feeling === b.feeling ? "cause" : a.event === b.event ? "emotion" : "both";
    return { id, ending, versions, change };
  });
  if (new Set(pairs.map(p => p.id)).size !== 48 || !pairs.some(p => p.id === "B03")) throw new Error("Missing story pair");
  // Picked before collecting answers. Keep the download in the study's original order.
  pairs.sort((a, b) => Number(b.id === "B03") - Number(a.id === "B03"));
  return { pairs, readers: names.filter(name => name !== firstReading) };
}

export function stakesView(data: ReturnType<typeof stakes>, group = "all", index = 0,
                           expanded = false, against = data.readers[0]) {
  const subset = data.pairs.filter(pair => {
    const solved = (name: string) => pair.versions.every(v => v.picks.some(r => r.name === name && r.correct));
    if (group === "missed") return !solved(firstReading);
    if (group === "split") return solved(firstReading) !== solved(against);
    return group === "all" || group === pair.change;
  });
  const state = { group, against, expanded, available: !!subset.length, multiple: subset.length > 1 };
  if (!subset.length) return state;
  const i = (index % subset.length + subset.length) % subset.length;
  const { id, ending, versions } = subset[i];
  const readings = versions.map(({ opening, feeling, event, picks }) => ({
    opening, ending, feeling, event,
    picks: picks.filter(p => expanded || p.name === firstReading || p.name === against),
  }));
  return { ...state, readings, position: `${i + 1} of ${subset.length}`, id };
}
