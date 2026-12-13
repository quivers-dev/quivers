const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)");
const moveDuration = 340;
const easing = "cubic-bezier(.35, 0, .25, 1)";
const translate = ([x, y]) => x + "px " + y + "px";

export function captureGraph(plot) {
    const top = plot.getBoundingClientRect().top;
    if (reducedMotion().matches) return { top };
    const bounds = plot.querySelector("svg").getBoundingClientRect();
    const nodes = new Map([...plot.querySelectorAll(".qv-network-marks .qv-network-node")].map(element => {
        const dot = element.querySelector(".qv-network-dot").getBoundingClientRect();
        const point = [dot.left + dot.width / 2 - bounds.left, dot.top + dot.height / 2 - bounds.top];
        return [element.dataset.key, { element, point }];
    }));
    return { top, nodes, center: plot.querySelector(".qv-center")?.dataset.key };
}

export function moveGraph(previous, { plot, marks, arrows, markers, positions, centerKey }) {
    const preference = reducedMotion();
    if (preference.matches || !marks.animate) return;
    const effects = [], exits = [];
    function animate(element, frames, timing) {
        effects.push(element.animate(frames, { fill: "backwards", ...timing }));
    }
    for (const [key, { element }] of markers) {
        const old = previous.nodes.get(key)?.point;
        if (!old) {
            animate(element, [{ opacity: 0 }, { opacity: 1 }], { delay: 90, duration: 220, easing });
            continue;
        }
        const point = positions.get(key);
        const delta = [old[0] - point[0], old[1] - point[1]];
        if (Math.hypot(...delta) < 1) continue;
        const frames = [{ translate: translate(delta) }, { translate: "0px 0px" }];
        const start = previous.nodes.get(centerKey)?.point;
        if (key === previous.center && start && Math.hypot(point[0] - start[0], point[1] - start[1]) < 28) {
            const scale = Math.min(.25, 40 / Math.hypot(...delta));
            frames.splice(1, 0, { translate: translate([delta[0] / 2 + delta[1] * scale,
                delta[1] / 2 - delta[0] * scale]) });
        }
        animate(element, frames, { duration: moveDuration, easing });
    }
    for (const [key, { element, point }] of previous.nodes) {
        if (markers.has(key)) continue;
        const ghost = element.cloneNode(true);
        ghost.inert = true;
        ghost.setAttribute("aria-hidden", "true");
        ghost.removeAttribute("data-key");
        ghost.removeAttribute("href");
        ghost.removeAttribute("aria-describedby");
        ghost.classList.remove("qv-node-link", "qv-center");
        ghost.style.left = point[0] + "px";
        ghost.style.top = point[1] + "px";
        ghost.style.pointerEvents = "none";
        plot.append(ghost);
        exits.push(ghost);
        animate(ghost, [{ opacity: 1 }, { opacity: 0 }], { duration: 125, easing: "ease-out", fill: "forwards" });
    }
    animate(arrows, [{ opacity: 0 }, { opacity: 1 }], { delay: 135, duration: 205, easing });
    plot.toggleAttribute("data-animating", true);
    function finish() {
        preference.removeEventListener("change", changeMotion);
        for (const exit of exits) exit.remove();
        plot.removeAttribute("data-animating");
    }
    function stop() {
        effects.forEach(effect => effect.cancel());
        finish();
    }
    function changeMotion(event) {
        if (event.matches) stop();
    }
    preference.addEventListener("change", changeMotion);
    // Cancellation rejects finished, including on fast consecutive traversal.
    void Promise.allSettled(effects.map(effect => effect.finished)).then(finish);
    return stop;
}
