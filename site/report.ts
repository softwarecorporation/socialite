import { render } from "@tschk/moonshine-dom/dom";
import { createMemo, createSignal } from "@tschk/moonshine-dom/reactive";
import Chart from "../.cache/chart/CrepusEmit.moonshine-dom";
import Examples from "../.cache/examples/CrepusEmit.moonshine-dom";
import { chart, detail, example, initial, results } from "./readings";

async function start() {
  const response = await fetch("readings.json");
  if (!response.ok) throw new Error("Cannot load readings");
  const report = results(await response.json());
  const explorer = document.getElementById("explorer");
  const figure = document.getElementById("report");
  if (!explorer || !figure) throw new Error("Missing benchmark containers");

  const data = chart(report);
  const [compare, setCompare] = createSignal(true);
  const [baseline, setBaseline] = createSignal<"alone" | "control">("alone");
  const [index, show] = createSignal(0);
  figure.replaceChildren();
  render(() => Chart({
    scope: () => ({
      ...data, interactive: true, compare: compare(), baseline: baseline(),
      simpler: compare() && baseline() === "control",
      detail: detail(data.bars[index()], compare() && baseline()),
    }),
    handlers: {
      compare(event: Event) {
        if (event.currentTarget instanceof HTMLInputElement) setCompare(event.currentTarget.checked);
      },
      baseline(event: Event) {
        const field = event.currentTarget;
        if (field instanceof HTMLSelectElement && (field.value === "alone" || field.value === "control")) {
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

  const [filters, update] = createSignal(initial);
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
  explorer.addEventListener("keydown", event => {
    if (!(event.target instanceof HTMLButtonElement) || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.key === "ArrowLeft") move(-1);
    if (event.key === "ArrowRight") move(1);
  });
  document.documentElement.classList.add("interactive");
}

start().catch(() => document.querySelector("#unavailable")?.removeAttribute("hidden"));
