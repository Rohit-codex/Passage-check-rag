const form = document.querySelector("#question-form");
const exampleQuestion = document.querySelector("#example-question");
const questionInput = document.querySelector("#question");
const status = document.querySelector("#status");
const result = document.querySelector("#result");
const answerPlaceholder = document.querySelector("#answer-placeholder");
const answer = document.querySelector("#answer");
const answerTitle = document.querySelector("#answer-title");
const sourceViewer = document.querySelector("#source-viewer");
const usedSources = document.querySelector("#used-sources");
const citedPassages = document.querySelector("#cited-passages");
const otherSources = document.querySelector("#other-sources");
const otherSourcesLabel = document.querySelector("#other-sources-label");
const otherPassages = document.querySelector("#other-passages");
const submit = document.querySelector("#submit");
const generator = document.querySelector("#generator");
const motion = window.Motion;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

function reveal(elements, distance = 10) {
  if (!motion || reducedMotion.matches) return;
  motion.animate(elements, { opacity: [0.6, 1], y: [distance, 0] }, {
    duration: 0.42, ease: [0.22, 1, 0.36, 1], delay: motion.stagger(0.055),
  });
}

if (motion && window.IntersectionObserver) {
  motion.inView(".hero", (hero) => reveal(Array.from(hero.children), 10), { amount: 0.35 });
}

const sectionLinks = document.querySelectorAll(".masthead nav a");

function markCurrentSection() {
  const hash = location.hash.startsWith("#guide-") ? "#guide" : location.hash;
  for (const link of sectionLinks) {
    if (link.hash === hash) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}

window.addEventListener("hashchange", markCurrentSection);
markCurrentSection();

exampleQuestion.addEventListener("change", () => {
  if (exampleQuestion.value) questionInput.value = exampleQuestion.value;
});

questionInput.addEventListener("input", () => {
  if (exampleQuestion.value !== questionInput.value) exampleQuestion.value = "";
});

async function configureGenerator() {
  try {
    const response = await fetch("/api/config");
    if (!response.ok) throw new Error();
    const config = await response.json();
    if (!config.local_model) return;

    const local = generator.querySelector('option[value="local"]');
    local.textContent = `${config.model_hosted ? "Hosted model" : "Local model"} · ${config.local_model}`;
    local.disabled = false;
    local.hidden = false;
  } catch {
    if (!status.textContent) status.textContent = "Could not check model availability. Extractive answers are still available.";
  }
}

function renderClaim(claim) {
  const paragraph = document.createElement("p");
  // Format inline code without interpreting model output as HTML or rewriting the claim.
  for (const [index, part] of claim.text.split(/(?<!`)(`[^`\n]+`)(?!`)/g).entries()) {
    if (index % 2 === 0) {
      paragraph.append(part);
    } else {
      const code = document.createElement("code");
      code.textContent = part.slice(1, -1);
      paragraph.append(code);
    }
  }
  return paragraph;
}

function renderPassage(passage, cited) {
  const item = document.createElement("li");
  item.value = passage.rank;
  const details = document.createElement("details");
  const title = document.createElement("summary");
  title.textContent = passage.doc_id.replaceAll("-", " ");
  const quote = document.createElement("p");
  quote.textContent = passage.text;
  details.append(title, quote);

  const url = new URL(passage.url, location.href);
  if (url.protocol === "https:" && url.hostname === "fastapi.tiangolo.com") {
    const source = document.createElement("a");
    source.href = url.href;
    source.textContent = "Open FastAPI source";
    source.target = "_blank";
    source.rel = "noopener noreferrer";
    details.append(source);
  }
  details.open = cited;
  item.append(details);
  return item;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submit.disabled) return;
  const query = new URLSearchParams(new FormData(form));
  if (!query.get("q").trim()) {
    status.textContent = "Enter a question.";
    return;
  }
  submit.disabled = true;
  result.hidden = true;
  answerPlaceholder.hidden = true;
  const localAnswer = query.get("generator") === "local";
  let pending = ["bm25", "lexical", "guide"].includes(query.get("retriever"))
    ? "Searching with BM25…"
    : "Searching passages. MiniLM may take a moment to load on the first run.";
  if (localAnswer) pending += " Then the model will compose an answer.";
  status.textContent = pending;
  try {
    const response = await fetch(`/api/ask?${query}`);
    if (!response.headers.get("content-type")?.includes("application/json")) {
      throw new Error("The service didn’t return an answer. Try again in a moment.");
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    const answerTitles = { extractive: "Extractive answer", "evidence-extractive": "Evidence extracts",
      offline: "Focused extracts", guide: "Guide answer", local: `Model answer · ${data.model}` };
    answerTitle.textContent = answerTitles[data.generator];
    if (data.abstained) {
      const message = document.createElement("p");
      message.textContent = data.answer;
      answer.replaceChildren(message);
    } else {
      answer.replaceChildren(...data.claims.map(renderClaim));
    }
    const cited = new Set(data.claims.flatMap((claim) => claim.citations));
    const used = data.chunks.filter((passage) => cited.has(passage.rank));
    const unused = data.chunks.filter((passage) => !cited.has(passage.rank));
    sourceViewer.hidden = data.chunks.length === 0;
    sourceViewer.open = false;
    citedPassages.replaceChildren(...used.map((passage) => renderPassage(passage, true)));
    otherPassages.replaceChildren(...unused.map((passage) => renderPassage(passage, false)));
    usedSources.hidden = used.length === 0;
    otherSources.hidden = unused.length === 0;
    otherSources.open = used.length === 0;
    otherSourcesLabel.textContent = used.length ? "Show other retrieved passages" : "Show retrieved passages";
    status.textContent = `${data.chunks.length} passages retrieved. ${cited.size} cited.`;
    result.hidden = false;
    reveal(result.querySelectorAll(":scope > :not([hidden])"), 8);
  } catch (error) {
    status.textContent = error.message || "Could not run the question. Try again.";
  } finally {
    submit.disabled = false;
  }
});

configureGenerator();
