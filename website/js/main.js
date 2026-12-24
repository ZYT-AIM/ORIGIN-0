document.addEventListener("DOMContentLoaded", () => {
  // KaTeX: render \( \) inline and \[ \] display math.
  if (window.renderMathInElement) {
    renderMathInElement(document.body, {
      delimiters: [
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  }

  // Build TOC from h2/h3 that have ids.
  const toc = document.getElementById("toc-list");
  const headings = [...document.querySelectorAll("main h2[id], main h3[id]")];
  let currentSub = null;
  headings.forEach((h) => {
    const li = document.createElement("li");
    const a = document.createElement("a");
    a.href = "#" + h.id;
    a.textContent = h.dataset.toc || h.childNodes[0].textContent.trim();
    li.appendChild(a);
    if (h.tagName === "H2") {
      toc.appendChild(li);
      currentSub = document.createElement("ul");
      li.appendChild(currentSub);
    } else if (currentSub) {
      currentSub.appendChild(li);
    }
  });

  // Scrollspy.
  const links = new Map([...toc.querySelectorAll("a")].map((a) => [a.hash.slice(1), a]));
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          links.forEach((a) => a.classList.remove("active"));
          links.get(e.target.id)?.classList.add("active");
        }
      });
    },
    { rootMargin: "0px 0px -75% 0px" }
  );
  headings.forEach((h) => observer.observe(h));

  // Lightbox for figures.
  const box = document.getElementById("lightbox");
  const boxImg = box.querySelector("img");
  document.querySelectorAll("figure img").forEach((img) => {
    img.addEventListener("click", () => {
      boxImg.src = img.src;
      box.classList.add("open");
    });
  });
  box.addEventListener("click", () => box.classList.remove("open"));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") box.classList.remove("open");
  });

  // Review mode: only with ?review=1, served by review_server.py.
  if (new URLSearchParams(location.search).has("review")) {
    const css = document.createElement("link");
    css.rel = "stylesheet";
    css.href = "css/review.css";
    document.head.appendChild(css);
    const js = document.createElement("script");
    js.src = "js/review.js";
    document.body.appendChild(js);
  }
});
