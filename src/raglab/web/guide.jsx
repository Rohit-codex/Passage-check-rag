import * as Accordion from "@radix-ui/react-accordion";
import { useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

// shadcn's Radix Accordion composition, styled with the lab's existing CSS.
function GuideAccordion({ topics }) {
  const guide = useRef(null);

  useEffect(() => {
    const motion = window.Motion;
    if (!motion || !window.IntersectionObserver || reducedMotion.matches) return;
    const items = Array.from(guide.current.querySelectorAll("[data-slot='accordion-item']"));
    return motion.inView(guide.current, () => {
      if (reducedMotion.matches) return;
      motion.animate(items, { opacity: [0.68, 1], y: [8, 0] }, {
        duration: 0.38, ease: [0.22, 1, 0.36, 1], delay: motion.stagger(0.045),
      });
    }, { amount: 0.2 });
  }, []);

  return (
    <Accordion.Root ref={guide} type="single" collapsible data-slot="accordion">
      {topics.map(({ id, title, description, explanation, pairings, action }) => (
        <Accordion.Item key={id} id={id} value={id} data-slot="accordion-item">
          <Accordion.Header>
            <Accordion.Trigger data-slot="accordion-trigger">{title}</Accordion.Trigger>
          </Accordion.Header>
          <Accordion.Content data-slot="accordion-content">
            <div className="accordion-copy">
              <p>{description}</p>
              {explanation && <p>{explanation}</p>}
              {pairings.length > 0 && (
                <ul className="guide-pairings">
                  {pairings.map(({ name, use }) => <li key={name}><strong>{name}</strong><span>{use}</span></li>)}
                </ul>
              )}
              {action && <a className="guide-action" href={action.href}>{action.text}</a>}
            </div>
          </Accordion.Content>
        </Accordion.Item>
      ))}
    </Accordion.Root>
  );
}

const mount = document.getElementById("guide-accordion");
if (mount) {
  const topics = Array.from(mount.querySelectorAll(".guide-card"), (card) => {
    const action = card.querySelector(".guide-action");
    return {
      id: card.id,
      title: card.querySelector("h3").textContent.trim(),
      description: card.querySelector("p").textContent.trim(),
      explanation: card.querySelector("details p")?.textContent.trim(),
      pairings: Array.from(card.querySelectorAll(".guide-pairings li"), (item) => ({
        name: item.querySelector("strong").textContent.trim(),
        use: item.querySelector("span").textContent.trim(),
      })),
      action: action && { href: action.getAttribute("href"), text: action.textContent.trim() },
    };
  });
  createRoot(mount).render(<GuideAccordion topics={topics} />);
}
