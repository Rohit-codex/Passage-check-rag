const names = {
  bm25: "BM25",
  dense: "MiniLM",
  hybrid: "Hybrid",
  contextual: "Expanded hybrid",
  topic: "Topic-aware hybrid",
  focused: "Focused hybrid",
  lexical: "Focused BM25",
  guide: "Guide BM25",
  diverse: "Diverse hybrid",
};
const generatorNames = { extractive: "Extractive baseline", "evidence-extractive": "Evidence extracts",
  local: "Qwen2.5 1.5B", qwen3: "Qwen3 4B", offline: "Focused extracts", guide: "Guide answers" };
const guideBenchmark = { id: "offline-guide-retrieval", label: "Offline guide benchmark" };
const accuracyBenchmark = { id: "accuracy-retrieval", label: "Accuracy benchmark" };
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const benchmark = document.querySelector("#retrieval-benchmark");
const availableRetrievers = new Set(Array.from(
  document.querySelectorAll("#retriever option:enabled:not([hidden])"), (option) => option.value,
));
const evaluationStatus = document.querySelector("#evaluation-status");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function rowLabel(retriever, note) {
  const label = element("th", names[retriever]);
  label.scope = "row";
  if (note) label.append(element("small", note));
  return label;
}

function metric(value, counts, withMeter = false) {
  if (value === null) return element("td", "Pending review");
  const cell = element("td", null, "evaluation-metric");
  cell.append(element("strong", percent.format(value)));
  if (counts) cell.append(element("small", counts));
  if (withMeter) {
    const meter = element("meter");
    meter.value = value;
    meter.setAttribute("aria-hidden", "true");
    cell.append(meter);
  }
  return cell;
}

function retrievalRow(result, depth, benchmarkLabel) {
  const row = element("tr");
  row.append(
    rowLabel(result.retriever, benchmarkLabel),
    metric(result.hit, `Hit@${depth} · ${result.hits}/${result.answerable_count} questions`, true),
    metric(result.recall),
    element("td", result.mrr === null ? "—" : result.mrr.toFixed(3), "evaluation-metric"),
  );
  return row;
}

function renderRetrieval(report, guideReport) {
  const { rows, questions, top_k: depth } = report;
  const answerable = rows[0].answerable_count;
  document.querySelector("#retrieval-benchmark-info").textContent =
    `${questions} benchmark questions · ${answerable} answerable · top ${depth} passages`;
  const availableRows = rows.filter((result) => availableRetrievers.has(result.retriever));
  const guideResult = guideReport?.rows.find((result) => result.retriever === "guide");
  const showGuide = guideResult && availableRetrievers.has("guide") && !rows.some((row) => row.retriever === "guide");
  document.querySelector("#retrieval-metric-rows").replaceChildren(
    ...availableRows.map((result) => retrievalRow(result, depth)),
    ...(showGuide ? [retrievalRow(guideResult, guideReport.top_k, guideBenchmark.label)] : []),
  );
}

function faithfulnessRow(result, benchmarkLabel) {
  const row = element("tr");
  const counts = result.counts;
  const generator = generatorNames[result.generator];
  row.append(
    rowLabel(result.retriever, benchmarkLabel ? `${generator} · ${benchmarkLabel}` : generator),
    metric(result.faithfulness, `${counts.supported_claims}/${counts.reviewed_claims} claims`, true),
    metric(result.correctness, `${counts.correct_answers}/${counts.scored_correctness} questions`),
  );
  return row;
}

function renderFaithfulness(report, title, supplementalReviews) {
  const info = document.querySelector("#review-benchmark-info");
  const table = document.querySelector('[aria-labelledby="faithfulness-title"] table');
  const rows = report?.rows ?? [];
  const reviewed = rows.length > 0;
  const supplementalRows = supplementalReviews.filter(({ result }) => !rows.some((row) =>
    row.generator === result.generator && row.retriever === result.retriever));
  table.hidden = !reviewed && !supplementalRows.length;
  const target = document.querySelector("#accuracy-target");
  target.hidden = !(reviewed && report.target);
  if (!target.hidden) {
    const best = Math.max(...report.rows.map((row) => row.counts.correct_answers));
    target.textContent = `Best on this benchmark ${best}/${report.questions} · Target ${report.target}/${report.questions}`;
  }
  info.textContent = reviewed
    ? `${title} · ${report.questions} questions · Codex-assisted review`
    : "Claim review is pending for this benchmark.";

  document.querySelector("#faithfulness-rows").replaceChildren(
    ...rows.map((row) => faithfulnessRow(row)),
    ...supplementalRows.map(({ result, label }) => faithfulnessRow(result, label)),
  );
}

async function loadEvaluation() {
  evaluationStatus.textContent = "Loading saved benchmark results…";
  try {
    const response = await fetch("/api/evaluation");
    if (!response.ok) throw new Error();
    const data = await response.json();
    const guideReport = data.retrieval.find((report) => report.id === guideBenchmark.id);
    const supplementalReviews = [
      { result: data.accuracy_faithfulness?.rows.find((row) => row.generator === "qwen3"), label: accuracyBenchmark.label },
      { result: data.offline_guide_faithfulness?.rows.find((row) => row.generator === "guide" && row.retriever === "guide"),
        label: guideBenchmark.label },
    ].filter(({ result }) => result);
    const reviews = { "capacity-retrieval": data.capacity_faithfulness, "held-out": data.faithfulness };
    for (const [id, label, review] of [
      [accuracyBenchmark.id, accuracyBenchmark.label, data.accuracy_faithfulness],
      [guideBenchmark.id, guideBenchmark.label, data.offline_guide_faithfulness],
      ["offline-direct-retrieval", "Offline verification benchmark", data.offline_verification_faithfulness],
    ]) {
      if (!review) continue;
      const option = element("option", label);
      option.value = id;
      benchmark.insertBefore(option, benchmark.options[0]);
      reviews[id] = review;
    }
    benchmark.selectedIndex = 0;
    const selectBenchmark = () => {
      const selected = benchmark.value;
      renderRetrieval(data.retrieval.find((report) => report.id === selected), guideReport);
      renderFaithfulness(reviews[selected], benchmark.selectedOptions[0].textContent, supplementalReviews);
    };
    selectBenchmark();
    benchmark.addEventListener("change", () => {
      selectBenchmark();
      if (window.Motion && !reducedMotion.matches) {
        window.Motion.animate(document.querySelectorAll(".evaluation-table tbody:not([hidden])"),
          { opacity: [0.55, 1] }, { duration: 0.24, ease: "easeOut" });
      }
    });
    document.querySelector("#evaluation-results").hidden = false;
    evaluationStatus.textContent = "";
  } catch {
    evaluationStatus.textContent = "Saved evaluation results are unavailable. Try reloading the page.";
  }
}

loadEvaluation();
