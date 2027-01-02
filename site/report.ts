import { render } from "@tschk/moonshine-dom/dom";
import { createMemo, createSignal } from "@tschk/moonshine-dom/reactive";
import Call from "../.cache/call/CrepusEmit.moonshine-dom";
import Chart from "../.cache/chart/CrepusEmit.moonshine-dom";
import Choices from "../.cache/choices/CrepusEmit.moonshine-dom";
import Emotions from "../.cache/emotions/CrepusEmit.moonshine-dom";
import Examples from "../.cache/examples/CrepusEmit.moonshine-dom";
import Focus from "../.cache/focus/CrepusEmit.moonshine-dom";
import Passages from "../.cache/passages/CrepusEmit.moonshine-dom";
import Requirements from "../.cache/requirements/CrepusEmit.moonshine-dom";
import Stakes from "../.cache/stakes/CrepusEmit.moonshine-dom";
import Voices from "../.cache/voices/CrepusEmit.moonshine-dom";
import { calls, conversation, firstCall } from "./calls";
import { choices, choiceView } from "./choices";
import { emotions, emotionView, reactions, reactionView } from "./emotions";
import { type Baseline, chart, detail, example, initial, results } from "./readings";
import { requirements, requirementView } from "./requirements";
import { exchanges, passages, signalView } from "./signals";
import { stakes, stakesView } from "./stakes";
import { voices, voiceView } from "./voices";

async function load(name: string): Promise<unknown> {
  const response = await fetch(`${name}.json`);
  if (!response.ok) throw new Error(`Cannot load ${name}`);
  return response.json();
}

function arrows(container: HTMLElement, move: (delta: number) => void) {
  container.addEventListener("keydown", event => {
    if (!(event.target instanceof HTMLButtonElement) || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.key === "ArrowLeft") move(-1);
    if (event.key === "ArrowRight") move(1);
  });
}

type Calls = ReturnType<typeof calls>;
const query = new URLSearchParams(location.search);

function ranking(singles: Calls, pairs: Calls, browse: (paired: boolean, opponent?: string) => void) {
  const id = singles.fresh ? "replication" : "contrast";
  const table = document.querySelector<HTMLTableElement>(`#${id} .leaderboard table`);
  if (!table) throw new Error(`Missing ${id} ranking`);
  const body = table.tBodies[0];
  const rows = singles.ranks.map((rank, i) => {
    const pair = pairs.ranks.find(r => r.key === rank.key);
    const row = body.rows[i];
    if (row.cells[0].textContent !== rank.name) throw new Error("Leaderboard and data differ");
    return { ...rank, both: pair?.both, row };
  });
  let paired = false;
  for (const header of table.querySelectorAll<HTMLElement>("th[data-score]")) {
    const score = header.dataset.score;
    if (score !== "average" && score !== "caught" && score !== "direct" && score !== "both") continue;
    const button = document.createElement("button");
    button.append(...header.childNodes);
    header.append(button);
    const sort = (ascending: boolean) => {
      table.querySelector("[aria-sort]")?.removeAttribute("aria-sort");
      header.setAttribute("aria-sort", ascending ? "ascending" : "descending");
      paired = score === "both";
      const sorted = rows.toSorted((a, b) => {
        const left = a[score], right = b[score];
        if (left === right) return a.name.localeCompare(b.name, "en");
        if (left === undefined) return 1;
        if (right === undefined) return -1;
        return ascending ? left - right : right - left;
      });
      body.replaceChildren(...sorted.map(r => r.row));
    };
    button.addEventListener("click", () => sort(header.getAttribute("aria-sort") === "descending"));
    if (query.get("sort") === score) sort(false);
  }
  document.querySelector(`#${id} [data-browse]`)?.addEventListener("click", () => browse(paired));
  for (const link of document.querySelectorAll<HTMLAnchorElement>(`#${id} [data-replay]`)) {
    const row = singles.later.find(r => r.key === link.dataset.replay);
    if (!row) {
      link.replaceWith(link.textContent ?? "");
      document.querySelector(`#${id} .replay-error`)?.removeAttribute("hidden");
      continue;
    }
    link.addEventListener("click", () => browse(false, row.key));
  }
  for (const { key, name, row, both } of rows) {
    if (key === singles.primary.key) continue;
    const cell = row.cells[0];
    const link = document.createElement("a");
    link.textContent = name;
    link.href = "#call-controls";
    link.setAttribute("aria-label", `${name}: show disagreements with Socialite`);
    link.addEventListener("click", () => browse(paired && both !== undefined, key));
    cell.replaceChildren(link);
  }
}

function browse<T>(id: "signal" | "emotion" | "focus" | "stakes" | "requirement" | "choice" | "voice" | "sharing" | "line", rows: T | null, component: typeof Passages,
                   view: (rows: T, group?: string, index?: number, expanded?: boolean, against?: string) => object) {
  const browser = document.getElementById(`${id}-browser`);
  if (!browser || !rows) {
    browser?.querySelectorAll(".filters, .readers-toggle").forEach(el => el.remove());
    const notice = document.getElementById(`${id}-unavailable`);
    notice?.querySelector("button")?.addEventListener("click", () => location.reload());
    notice?.removeAttribute("hidden");
    return;
  }
  const [page, change] = createSignal<{ group?: string; index: number; expanded?: boolean; against?: string }>({ index: 0 });
  const turn = (step: number) => change(p => ({ ...p, index: p.index + step }));
  function pick(event: Event, field: "group" | "against") {
    const select = event.currentTarget;
    // Changing the circumstances keeps the same story. Filters change the list itself.
    if (select instanceof HTMLSelectElement) {
      const sameList = id === "requirement" || (field === "against" && ["choice", "voice", "sharing", "line"].includes(id));
      change(p => ({ ...p, [field]: select.value, index: sameList ? p.index : 0 }));
    }
  }
  browser.replaceChildren();
  render(() => component({
    scope: createMemo(() => view(rows, page().group, page().index, page().expanded, page().against)),
    handlers: {
      prev: () => turn(-1), next: () => turn(1),
      compare: (event: Event) => pick(event, "against"),
      choose: (event: Event) => pick(event, "group"),
      expand(event: Event) {
        const field = event.currentTarget;
        if (field instanceof HTMLInputElement) change(p => ({ ...p, expanded: field.checked }));
      },
    },
  }), browser);
  browser.querySelector(`#${id}-result, .voice-result`)?.setAttribute("aria-live", "polite");
  arrows(browser, turn);
  for (const link of document.querySelectorAll<HTMLAnchorElement>(`a[href="#${id}-browser"][data-set]`)) {
    link.addEventListener("click", () => change({ group: link.dataset.set, index: 0, expanded: link.hasAttribute("data-all") }));
  }
}

async function start() {
  const later = load("later").then(value => {
    if (!value || typeof value !== "object" || !("replication" in value) || !("contrast" in value)) throw new Error("Missing replays");
    return value;
  }).catch(() => null);
  const singlesFor = async (file: string, round: "replication" | "contrast") => {
    const [report, replay] = await Promise.all([load(file), later]);
    try {
      return calls(report, replay?.[round]);
    } catch {
      // A stale follow-up must not hide the original controls or rankings.
      return calls(report);
    }
  };
  const [report, singles, pairs, firstSingles, firstPairs, crossed, notes, messages, focus, stories, scenarios, preferences, writers, sharing, lines] = await Promise.all([
    load("readings").then(results), singlesFor("calls", "replication"), load("history").then(calls),
    singlesFor("first-calls", "contrast"), load("first-history").then(calls), load("crossed").then(calls),
    Promise.all([load("signals").then(passages), load("exchanges").then(exchanges)])
      .then(([first, revised]) => ({ first, revised })).catch(() => null),
    load("emotions").then(emotions).catch(() => null),
    load("focus").then(reactions).catch(() => null),
    load("stakes").then(stakes).catch(() => null),
    load("requirements").then(requirements).catch(() => null),
    load("choices").then(choices).catch(() => null),
    load("voices").then(voices).catch(() => null),
    load("sharing").then(data => voices(data, "sharing")).catch(() => null),
    load("lines").then(data => voices(data, "meaning")).catch(() => null),
  ]);
  const explorer = document.getElementById("explorer");
  const figure = document.getElementById("report");
  const viewer = document.getElementById("call-browser");
  const reader = document.querySelector<HTMLSelectElement>("#reader");
  const against = document.querySelector<HTMLSelectElement>("#against");
  const filter = document.querySelector<HTMLSelectElement>("#call-filter");
  const test = document.querySelector<HTMLSelectElement>("#call-test");
  if (!explorer || !figure || !viewer || !reader || !against || !filter || !test) throw new Error("Missing benchmark controls");

  const suites = new Map([pairs, singles, firstPairs, firstSingles, crossed].map(suite => [suite.test, suite]));
  const [selection, change] = createSignal({ ...firstCall(pairs), report: pairs });
  const step = (delta: number) => change(s => ({ ...s, index: s.index + delta, swapped: false }));
  const refresh = (opponent = against.value, index = 0, swapped = false) => {
    const suite = suites.get(test.value);
    if (!suite) throw new Error("Unknown call test");
    const note = reader.value === "note";
    const chosen = note ? suite.note : suite.primary;
    if (selection().report !== suite || selection().note !== note || !against.length) {
      const options = (label: string, rows: Calls["ranks"]) => {
        const group = document.createElement("optgroup");
        group.label = label;
        for (const row of rows) if (row.key !== chosen.key) group.append(new Option(row.name, row.key));
        return group;
      };
      against.replaceChildren(options("Other readers", suite.ranks), options("Socialite checks", suite.controls));
      if (suite.later.length) against.append(options("Later answers", suite.later));
    }
    against.value = opponent === chosen.key ? (note ? suite.primary.key : suite.note.key) : opponent;
    if (!against.value) against.value = firstCall(suite).against;
    change({ report: suite, note, against: against.value, filter: filter.value, index, swapped });
  };
  for (const field of [test, reader, against, filter]) field.addEventListener("change", () => refresh());
  const compareCalls = (suite: Calls, opponent: string, show: string) => {
    test.value = suite.test;
    reader.value = "primary";
    filter.value = show;
    refresh(opponent);
  };
  for (const [single, pair] of [[singles, pairs], [firstSingles, firstPairs]]) {
    ranking(single, pair, (paired, opponent) => {
      const suite = paired ? pair : single;
      compareCalls(suite, opponent ?? firstCall(suite).against, opponent ? "different" : "all");
    });
  }
  for (const effect of document.querySelectorAll<HTMLElement>("[data-effect]")) {
    const link = document.createElement("a");
    link.href = "#call-controls";
    link.textContent = effect.textContent;
    link.addEventListener("click", () => compareCalls(singles, "socialite/last", effect.dataset.effect ?? "all"));
    effect.replaceChildren(link);
  }
  // Link to the published case number, never its position in a filtered list.
  const requested = suites.get(query.get("test") ?? "");
  const number = Number(query.get("call") ?? 1);
  const groupIndex = requested?.groups.findIndex(group => group.includes(number - 1)) ?? -1;
  if (requested && groupIndex >= 0) {
    test.value = requested.test;
    reader.value = query.get("reader") === "note" ? "note" : "primary";
    // A numbered call must stay visible even when it doesn't match a linked filter.
    filter.value = query.has("call") ? "all" : query.get("show") ?? "all";
    if (!filter.value) filter.value = "all";
    const round = document.querySelector<HTMLInputElement>(requested.fresh ? "#fresh" : "#earlier");
    if (round) round.checked = true;
    const second = requested.groups[groupIndex].indexOf(number - 1) >= 2;
    refresh(query.get("against") ?? firstCall(requested).against, groupIndex, second);
  } else refresh();
  viewer.replaceChildren();
  const [expanded, expand] = createSignal(false);
  render(() => Call({
    scope: createMemo(() => ({ ...conversation(selection().report, selection()), interactive: true, expanded: expanded() })),
    handlers: {
      prev: () => step(-1), next: () => step(1),
      swap: () => change(s => ({ ...s, swapped: !s.swapped })),
      expand(event: Event) {
        if (event.currentTarget instanceof HTMLInputElement) expand(event.currentTarget.checked);
      },
    },
  }), viewer);
  viewer.querySelector("#call-example")?.setAttribute("aria-live", "polite");
  arrows(viewer, step);

  const data = chart(report);
  const [compare, setCompare] = createSignal(true);
  const [baseline, setBaseline] = createSignal<Baseline>("alone");
  const [index, show] = createSignal(0);
  figure.replaceChildren();
  render(() => Chart({
    scope: () => ({
      ...data, interactive: true, compare: compare(), baseline: baseline(),
      simpler: compare() && baseline() === "control",
      original: compare() && baseline() === "prior",
      detail: detail(data.bars[index()], compare() && baseline()),
    }),
    handlers: {
      compare(event: Event) {
        if (event.currentTarget instanceof HTMLInputElement) setCompare(event.currentTarget.checked);
      },
      baseline(event: Event) {
        const field = event.currentTarget;
        if (field instanceof HTMLSelectElement && (field.value === "alone" || field.value === "control" || field.value === "prior")) {
          setBaseline(field.value);
          setCompare(true);
        }
      },
    },
  }), figure);
  figure.querySelector("#detail")?.setAttribute("aria-live", "polite");
  const buttons = figure.querySelectorAll<HTMLButtonElement>(".category");
  buttons.forEach((button, i) => {
    const column = button.closest<HTMLDivElement>(".column");
    button.setAttribute("aria-pressed", "false");
    const select = () => {
      buttons[index()].setAttribute("aria-pressed", "false");
      button.setAttribute("aria-pressed", "true");
      show(i);
    };
    if (i === 0) select();
    button.addEventListener("focus", select);
    button.addEventListener("click", select);
    button.addEventListener("keydown", event => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      const step = ["ArrowLeft", "ArrowUp"].includes(event.key) ? -1
        : ["ArrowRight", "ArrowDown"].includes(event.key) ? 1 : 0;
      if (!step) return;
      event.preventDefault();
      buttons[(i + step + buttons.length) % buttons.length].focus();
    });
    column?.addEventListener("pointermove", event => {
      if (event.pointerType === "mouse" && index() !== i) select();
    });
  });

  browse("signal", notes, Passages, signalView);
  browse("emotion", messages, Emotions, emotionView);
  browse("focus", focus, Focus, reactionView);
  browse("stakes", stories, Stakes, stakesView);
  browse("requirement", scenarios, Requirements, requirementView);
  browse("choice", preferences, Choices, choiceView);
  browse("voice", writers, Voices, voiceView);
  browse("sharing", sharing, Voices, voiceView);
  browse("line", lines, Voices, voiceView);
  for (const [id, options, initial] of [["focus", focus?.readers, "Socialite"],
    ["voice", writers?.readers, writers?.readers[0]],
    ["sharing", sharing?.readers, sharing?.readers[0]],
    ["line", lines?.readers, lines?.readers[0]],
    ["choice", preferences?.readers, preferences?.readers[0]],
    ["stakes", stories?.readers, stories?.readers[0]]] as const) {
    const comparison = document.querySelector<HTMLSelectElement>(`#${id}-against`);
    if (!options || !comparison || !initial) continue;
    // Crepuscularity 0.16.5 only accepts static options inside a picker.
    comparison.replaceChildren(...options.map(name => new Option(name, name)));
    comparison.value = initial;
  }

  const pair = Number(query.get("pair"));
  const [filters, update] = createSignal({
    ...initial, index: Number.isInteger(pair) && pair > 0 && pair <= report.pairs.length ? pair - 1 : 0,
  });
  const move = (delta: number) => update(f => ({ ...f, index: f.index + delta }));
  explorer.replaceChildren();
  render(() => Examples({
    scope: createMemo(() => example(report.pairs, filters())),
    handlers: {
      prev: () => move(-1), next: () => move(1),
      filter(event: Event) {
        const field = event.currentTarget;
        if (field instanceof HTMLSelectElement) update(f => ({ ...f, meaning: field.value, index: 0 }));
      },
      misses(event: Event) {
        const field = event.currentTarget;
        if (field instanceof HTMLInputElement) update(f => ({ ...f, misses: field.checked, index: 0 }));
      },
      different(event: Event) {
        const field = event.currentTarget;
        if (field instanceof HTMLInputElement) update(f => ({ ...f, different: field.checked, index: 0 }));
      },
    },
  }), explorer);
  explorer.querySelector("#example")?.setAttribute("aria-live", "polite");
  arrows(explorer, move);
  for (const section of document.querySelectorAll<HTMLDetailsElement>("details[id]")) {
    if (location.hash === `#${section.id}`) section.open = true;
    for (const link of document.querySelectorAll(`a[href="#${section.id}"]`)) {
      link.addEventListener("click", () => section.open = true);
    }
  }
  document.documentElement.classList.add("interactive");
}

start().catch(() => document.querySelector("#unavailable")?.removeAttribute("hidden"));
