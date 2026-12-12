let settleMath;
const mathReady = new Promise(resolve => { settleMath = resolve; });
let mathQueue = Promise.resolve();
window.quiversTypeset = function (content) {
  mathQueue = mathQueue.then(async function () {
    await mathReady;
    if (!window.MathJax.typesetPromise || (content && !content.isConnected)) return;
    if (!content) MathJax.typesetClear();
    MathJax.texReset();
    await MathJax.typesetPromise(content ? [content] : undefined);
  }).catch(function (error) {
    console.warn("Could not render mathematics", error);
  });
};

window.MathJax = {
  loader: { load: ["ui/safe"] },
  startup: {
    pageReady: function () {
      const ready = MathJax.startup.defaultPageReady();
      ready.then(() => settleMath(), () => settleMath());
      return ready;
    }
  },
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
    tags: "ams",
    packages: { "[-]": ["require", "autoload", "html"] },
    useLabelIds: true,
    macros: {
      llbracket: "[\\![",
      rrbracket: "]\\!]",
      semb: ["\\llbracket #1 \\rrbracket", 1]
    }
  },
  options: {
    safeOptions: { allow: { URLs: "none", classes: "none", cssIDs: "none", styles: "none" } },
    ignoreHtmlClass: ".*|",
    // Markdown headings are copied into Material's table of contents as plain
    // text, so include navigation links when a heading contains inline TeX.
    processHtmlClass: "arithmatex|md-nav__link|md-path__link|md-ellipsis"
  }
};

// Material's instant navigation replaces the article without reloading the
// page. Re-typeset the new article and reset equation numbering on each page.
if (typeof document$ !== "undefined") {
  document$.subscribe(function () {
    window.quiversTypeset();
  });
}
