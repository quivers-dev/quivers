const turn = 2 * Math.PI;
const clamp = (x, lower, upper) => Math.max(lower, Math.min(x, upper));
const distance = ([x, y], [u, v]) => Math.hypot(u - x, v - y);

export function graphDimensions(width) {
    if (width < 460) return { width, height: 400, label: 92, limit: 6 };
    if (width < 660) return { width, height: 440, label: 112, limit: 8 };
    return { width, height: 465, label: 125, limit: 10 };
}

export function radialLayout(center, leaves, { width, height, label }, previous) {
    const middle = [width / 2, height / 2];
    const positions = new Map([[center, middle]]);
    const occupied = [middle];
    const radii = [Math.min(width / 2 - label / 2 - 7, width * .38), height / 2 - 56];
    const ring = (index, count, scale = 1) => {
        const angle = -Math.PI / 2 + turn * index / count;
        return [middle[0] + Math.cos(angle) * radii[0] * scale,
            middle[1] + Math.sin(angle) * radii[1] * scale];
    };
    const slots = [1, .84, .68].flatMap(scale => Array.from({ length: 30 }, (_, i) => ring(i, 30, scale)));
    function room([x, y]) {
        return Math.min(...occupied.map(([u, v]) => Math.max(Math.abs(x - u) / (label - 5), Math.abs(y - v) / 66)));
    }
    function place(key, point) {
        positions.set(key, point);
        occupied.push(point);
    }
    const remaining = [];
    for (const [i, key] of leaves.entries()) {
        const oldKey = key === previous?.center ? center : key;
        const normalized = previous?.positions.get(oldKey);
        const from = normalized && [normalized[0] * width, normalized[1] * height];
        const preferred = from && [clamp(from[0], label / 2 + 7, width - label / 2 - 7),
            clamp(from[1], 52, height - 52)];
        if (preferred && room(preferred) >= 1) place(key, preferred);
        else remaining.push({ key, preferred: preferred || ring(i, leaves.length) });
    }
    for (const { key, preferred } of remaining) {
        let best, clearance = -1, displacement = Infinity;
        for (const point of [preferred, ...slots]) {
            const space = Math.min(1, room(point));
            const travel = distance(point, preferred);
            if (space > clearance || (space === clearance && travel < displacement)) {
                best = point;
                clearance = space;
                displacement = travel;
            }
        }
        place(key, best);
    }
    return { positions, memory: { center, positions: new Map([...positions].map(([key, [x, y]]) =>
        [key, [x / width, y / height]])) } };
}

// Liang–Barsky clipping tests the segment against the interior of a box.
export function crossesBox([x, y], [u, v], { left, right, top, bottom }) {
    let low = 0, high = 1;
    for (const [p, q] of [[x - u, x - left], [u - x, right - x], [y - v, y - top], [v - y, bottom - y]]) {
        if (!p) {
            if (q <= 0) return false;
        } else if (p < 0) low = Math.max(low, q / p);
        else high = Math.min(high, q / p);
        if (low >= high) return false;
    }
    return true;
}

function pointsAround(start, end, boxes, width, height) {
    const clear = (from, to) => boxes.every(box => !crossesBox(from, to, box));
    if (clear(start, end)) return [start, end];
    const points = [start, end, ...boxes.flatMap(({ left, right, top, bottom }) => [
        [left - 5, top - 5], [right + 5, top - 5], [right + 5, bottom + 5], [left - 5, bottom + 5],
    ]).filter(([x, y]) => x >= 3 && x <= width - 3 && y >= 3 && y <= height - 3)];
    const best = Array(points.length).fill(Infinity), previous = Array(points.length).fill(-1);
    const unvisited = new Set(points.keys());
    best[0] = 0;
    while (unvisited.size) {
        let current = -1, cost = Infinity;
        for (const i of unvisited) {
            if (best[i] < cost) { current = i; cost = best[i]; }
        }
        if (current < 0) break;
        if (current === 1) {
            const route = [end];
            for (let i = previous[1]; i >= 0; i = previous[i]) route.unshift(points[i]);
            return route;
        }
        unvisited.delete(current);
        for (const next of unvisited) {
            const travel = cost + distance(points[current], points[next]);
            if (travel >= best[next] || !clear(points[current], points[next])) continue;
            best[next] = travel;
            previous[next] = current;
        }
    }
    return null;
}

function toward([x, y], [u, v], run) {
    const scale = Math.min(.45, run / Math.max(1, distance([x, y], [u, v])));
    return [x + (u - x) * scale, y + (v - y) * scale];
}

function dock([x, y], [u, v], radius) {
    const scale = radius / Math.max(1, distance([x, y], [u, v]));
    return [x + (u - x) * scale, y + (v - y) * scale];
}

export function routeArrow(from, to, boxes, { width, height }, radii = [9, 9]) {
    const route = pointsAround(from, to, boxes, width, height);
    if (!route) return "";
    const start = dock(from, route[1], radii[0]);
    const end = dock(to, route.at(-2), radii[1]);
    if (route.length === 2) {
        const length = Math.max(1, distance(start, end));
        const bend = Math.min(.11, 24 / length);
        const [x, y] = start, [u, v] = end;
        const middle = [(x + u) / 2 - (v - y) * bend, (y + v) / 2 + (u - x) * bend];
        if (!boxes.some(box => crossesBox(start, middle, box) || crossesBox(middle, end, box)))
            return "M" + start + " Q" + middle + " " + end;
        return "M" + start + " L" + end;
    }
    route[0] = start;
    route[route.length - 1] = end;
    let path = "M" + start;
    for (let i = 1; i < route.length - 1; i++) {
        const corner = route[i];
        path += " L" + toward(corner, route[i - 1], 10) +
            " Q" + corner + " " + toward(corner, route[i + 1], 10);
    }
    return path + " L" + end;
}
