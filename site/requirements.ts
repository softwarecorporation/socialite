const attitudes = ["Wants to", "Would rather not", "Unclear"];
const constraints = ["Essential", "Optional", "Unclear"];

function decision(value: unknown): value is [number, number] {
  return Array.isArray(value) && value.length === 2 && value.every(v => v === 0 || v === 1 || v === 2);
}

export function requirements(data: unknown) {
  if (!data || typeof data !== "object" || !("situations" in data) || !Array.isArray(data.situations)
      || data.situations.length !== 48 || !("direct" in data) || !("trained" in data)) {
    throw new Error("Incomplete requirement comparison");
  }
  const readers = [data.direct, data.trained].map((cells, i) => {
    if (!Array.isArray(cells) || cells.length !== 432 || !cells.every(decision)) {
      throw new Error("Missing wish or requirement");
    }
    return { name: i ? "After training" : "Direct questions", cells };
  });
  const cases = data.situations.map((row: unknown, i) => {
    if (!Array.isArray(row) || row.length !== 11 || !row.every((s): s is string => typeof s === "string" && !!s.trim())
        || row[0] !== `${"ABCDEFGH"[Math.floor(i / 6)]}0${1 + i % 6}`) throw new Error("Invalid situation");
    const [id, person, goal, option, opening, ...facts] = row;
    const accessFirst = (i + Math.floor(i / 6)) % 2 === 1;
    return { id, person, goal, option, opening, facts, accessFirst, start: 9 * i };
  });
  // Open on the courier deadline from the README, keeping the original decision offsets.
  cases.unshift(...cases.splice(2, 1));
  return { cases, readers };
}

export function requirementView({ cases, readers }: ReturnType<typeof requirements>, group = "0", index = 0,
                                _expanded = false, against = "0") {
  const page = ((index % cases.length) + cases.length) % cases.length;
  const { id, person, goal, option, opening, facts, start, accessFirst } = cases[page];
  const wish = Number(group), need = Number(against);
  const attitude = facts[wish], access = facts[need + 3];
  const picks = readers.map(({ name, cells }) => {
    const [view, constraint] = cells[start + 3 * wish + need];
    return { name, view: attitudes[view], constraint: constraints[constraint],
      wishRight: view === wish, needRight: constraint === need };
  });
  return { group, against, position: `${page + 1} of ${cases.length}`, id, person, goal, option, opening,
    first: accessFirst ? access : attitude, second: accessFirst ? attitude : access, picks,
    intended: `${attitudes[wish]} · ${constraints[need]}` };
}
