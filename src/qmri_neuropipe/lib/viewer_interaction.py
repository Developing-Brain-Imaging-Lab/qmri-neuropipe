"""Pointer navigation for Workbench's Plotly slice viewer."""

# Plotly's rendered axes supply pixel/data conversions after zoom or pan.
# The browser draws a cursor preview immediately and coalesces requests for
# revised slices so pointer movement does not flood the local Dash server.
VIEWER_INTERACTION = r"""
<script>
(() => {
    const pickerTargets = {"viewer-native-open": "paths", "viewer-native-overlays": "overlays"};
    let picking = false;
    let nativePickerFailed = false;
    const status = (message) => window.dash_clientside.set_props("viewer-native-status", {children: message});
    const openPicked = (paths, target) => window.dash_clientside.set_props("viewer-native-picked", {
        data: {paths, target, event: Date.now()}
    });

    function browserPicker(target) {
        const input = document.createElement("input");
        input.type = "file";
        input.accept = ".nii,.nii.gz,.gz,.mgh,.mgz,.mif,.mif.gz";
        input.multiple = true;
        input.addEventListener("change", async () => {
            if (!input.files.length || picking) return;
            picking = true;
            status("Opening selected images…");
            const form = new FormData();
            for (const file of input.files) form.append("images", file);
            try {
                const response = await fetch("viewer/open-files", {method: "POST", body: form});
                const result = await response.json();
                if (!response.ok) throw new Error(result.error);
                status("");
                openPicked(result.paths, target);
            } catch (error) {
                status("Could not open the selected images. " + error.message);
            } finally {
                picking = false;
            }
        }, {once: true});
        // The file dialog must be opened directly in the user's click event.
        input.click();
    }

    document.addEventListener("click", async (event) => {
        const button = event.target instanceof Element &&
            event.target.closest("#viewer-native-open, #viewer-native-overlays");
        if (!button || picking) return;
        const target = pickerTargets[button.id];
        if (nativePickerFailed || typeof window.pywebview?.api?.choose !== "function") {
            browserPicker(target);
            return;
        }
        picking = true;
        try {
            const paths = await window.pywebview.api.choose(button.id);
            if (paths?.length) {
                status("");
                openPicked(paths, target);
            }
        } catch (_) {
            nativePickerFailed = true;
            status("Click again to open the browser’s system file chooser.");
        } finally {
            picking = false;
        }
    });

    const SVG = "http://www.w3.org/2000/svg";
    let drag, wheel, pending, timer, previewTimer;
    let sequence = 0;
    const clamp = (n, max) => Math.max(0, Math.min(max, n));

    const sliceGraph = () => document.querySelector("#slices .js-plotly-plot");
    // Slice graphs with crosshair navigation: the Viewer and the Synthetic MRI preview.
    const ROOTS = "#slices, #synthetic-preview";

    document.addEventListener("click", async (event) => {
        const button = event.target instanceof Element && event.target.closest("#viewer-snapshot");
        if (!button || button.disabled) return;
        const graph = sliceGraph();
        if (!graph?._fullLayout?.meta?.navigation || !window.Plotly) return;
        button.disabled = true;
        window.dash_clientside.set_props("viewer-snapshot-status", {children: ""});
        try {
            await window.Plotly.downloadImage(graph, {format: "png", filename: "qneuro-view", scale: 2});
        } catch (error) {
            window.dash_clientside.set_props("viewer-snapshot-status", {children: "Snapshot failed. " + error.message});
        } finally {
            button.disabled = false;
        }
    });
    let displayFrame;
    window.qneuroPreviewDisplay = (trigger, settings) => {
        cancelAnimationFrame(displayFrame);
        displayFrame = requestAnimationFrame(() => {
            const graph = sliceGraph();
            const plot = window.Plotly;
            if (!graph?.layout?.meta || !plot) return;
            if (trigger === "layer-opacity") {
                if (!settings.layer || !Number.isFinite(settings.opacity) ||
                    ["checker", "swipe"].includes(graph.layout.meta.comparison)) return;
                const traces = graph.data.flatMap((trace, index) =>
                    trace.meta?.layer === settings.layer ? [index] : []);
                if (traces.length) plot.restyle(graph, {opacity: settings.opacity / 100}, traces);
                return;
            }
            const bounds = graph.layout.meta.base_reference;
            if (!bounds || !Number.isFinite(settings.brightness) || !Number.isFinite(settings.width)) return;
            const [low, high] = bounds;
            const span = high - low;
            const center = low + span / 2 - span * settings.brightness / 100;
            const radius = span * settings.width / 200;
            const update = {"coloraxis.cmin": center - radius, "coloraxis.cmax": center + radius};
            const ticks = graph.layout.coloraxis?.colorbar?.tickvals?.length;
            if (ticks > 1) {
                update["coloraxis.colorbar.tickvals"] = Array.from({length: ticks}, (_, index) =>
                    center - radius + 2 * radius * index / (ticks - 1));
            }
            plot.relayout(graph, update);
        });
    };

    document.addEventListener("click", (event) => {
        const button = event.target instanceof Element &&
            event.target.closest("#viewer-reset-zoom, #viewer-zoom-in, #viewer-zoom-out");
        if (!button) return;
        const graph = sliceGraph();
        if (!graph?._fullLayout?.meta?.navigation) return;
        const factor = button.id === "viewer-zoom-in" ? 0.8 : 1.25;
        const update = {};
        for (const pane of panes(graph)) {
            for (const axis of [pane.x, pane.y]) {
                if (button.id === "viewer-reset-zoom") {
                    update[axis._name + ".autorange"] = true;
                } else {
                    const [start, end] = axis.range;
                    const center = (start + end) / 2;
                    update[axis._name + ".range"] = [center + (start - center) * factor,
                                                    center + (end - center) * factor];
                }
            }
        }
        if (Object.keys(update).length) window.Plotly?.relayout(graph, update);
    });

    function graphAt(event) {
        const graph = event.target instanceof Element ? event.target.closest(".js-plotly-plot") : null;
        return graph?.closest(ROOTS) ? graph : null;
    }

    function panes(graph) {
        const layout = graph?._fullLayout;
        if (!layout?.meta?.navigation) return [];
        return (graph.data || []).filter(trace => trace.coloraxis === "coloraxis" && trace.meta).map(trace => ({
            plane: trace.meta.plane, slice: trace.meta.slice, tile: trace.meta.tile,
            offset: trace.meta.offset || [0, 0],
            x: layout["xaxis" + (trace.xaxis || "x").slice(1)],
            y: layout["yaxis" + (trace.yaxis || "y").slice(1)]
        })).filter(pane => pane.x && pane.y);
    }

    function pointer(graph, event) {
        const rect = graph.getBoundingClientRect();
        return [event.clientX - rect.left, event.clientY - rect.top];
    }

    function paneAt(graph, event) {
        if (!graph) return;
        const [x, y] = pointer(graph, event);
        return panes(graph).find(p => {
            const px = x - p.x._offset, py = y - p.y._offset;
            if (px < 0 || px > p.x._length || py < 0 || py > p.y._length) return false;
            if (!p.tile) return true;
            const [left, right, bottom, top] = p.tile;
            const dx = p.x.p2d(px), dy = p.y.p2d(py);
            return dx >= left && dx < right && dy >= bottom && dy < top;
        });
    }

    function atPointer(graph, pane, event) {
        const nav = graph._fullLayout.meta.navigation;
        const [x, y] = pointer(graph, event);
        const other = [0, 1, 2].filter(axis => axis !== pane.plane);
        const position = nav.voxel.slice();
        position[pane.plane] = pane.slice;
        position[other[0]] = clamp(Math.round((pane.x.p2d(x - pane.x._offset) - pane.offset[0]) / nav.spacing[other[0]]),
                                   nav.shape[other[0]] - 1);
        position[other[1]] = clamp(Math.round((pane.y.p2d(y - pane.y._offset) - pane.offset[1]) / nav.spacing[other[1]]),
                                   nav.shape[other[1]] - 1);
        return position;
    }

    function showPreview(graph, voxel) {
        const nav = graph._fullLayout.meta.navigation;
        if (!nav.crosshairs) return;
        const wrapper = graph.closest(ROOTS);
        let svg = wrapper.querySelector(".slice-cursor-preview");
        if (!svg) {
            svg = document.createElementNS(SVG, "svg");
            svg.setAttribute("class", "slice-cursor-preview");
            wrapper.appendChild(svg);
        }
        svg.replaceChildren();
        graph.classList.add("slice-cursor-dragging");
        for (const pane of panes(graph)) {
            if (nav.mode === "lightbox" && pane.slice !== voxel[pane.plane]) continue;
            const axes = [0, 1, 2].filter(axis => axis !== pane.plane);
            const x = pane.x._offset + pane.x.d2p(pane.offset[0] + voxel[axes[0]] * nav.spacing[axes[0]]);
            const y = pane.y._offset + pane.y.d2p(pane.offset[1] + voxel[axes[1]] * nav.spacing[axes[1]]);
            let left = pane.x._offset, top = pane.y._offset;
            let right = left + pane.x._length, bottom = top + pane.y._length;
            if (pane.tile) {
                const [loX, hiX, loY, hiY] = pane.tile;
                right = Math.min(right, left + pane.x.d2p(hiX));
                bottom = Math.min(bottom, top + pane.y.d2p(loY));
                left = Math.max(left, left + pane.x.d2p(loX));
                top = Math.max(top, top + pane.y.d2p(hiY));
            }
            if (left >= right || top >= bottom) continue;
            const line = (x1, y1, x2, y2) => {
                const node = document.createElementNS(SVG, "line");
                for (const [key, value] of Object.entries({x1, y1, x2, y2})) node.setAttribute(key, value);
                svg.appendChild(node);
            };
            if (x >= left && x <= right) line(x, top, x, bottom);
            if (y >= top && y <= bottom) line(left, y, right, y);
        }
    }

    function clearPreview(graph) {
        graph.classList.remove("slice-cursor-dragging");
        graph.closest(ROOTS)?.querySelector(".slice-cursor-preview")?.remove();
    }

    function flush() {
        clearTimeout(timer);
        timer = undefined;
        if (pending) window.dash_clientside?.set_props(pending.store, {data: pending.data});
        pending = undefined;
    }

    function queue(graph, voxel) {
        const nav = graph._fullLayout.meta.navigation;
        // A graph may name its own store (the Synthetic MRI preview); the Viewer uses viewer-nav.
        pending = nav.store
            ? {store: nav.store, data: {voxel, shape: nav.shape, event: ++sequence}}
            : {store: "viewer-nav", data: {base: nav.base, volume: nav.volume, voxel, event: ++sequence}};
        if (timer === undefined) timer = setTimeout(flush, 45);
    }

    function move(event) {
        const pane = panes(drag.graph).find(p => p.plane === drag.plane && p.slice === drag.slice);
        if (!pane) return;
        const voxel = atPointer(drag.graph, pane, event);
        const key = voxel.join(",");
        if (key === drag.last) return;
        drag.last = key;
        showPreview(drag.graph, voxel);
        queue(drag.graph, voxel);
    }

    document.addEventListener("pointerdown", event => {
        if (event.button !== 0) return;
        const graph = graphAt(event);
        // The Synthetic MRI preview has no tool choice: dragging always moves the crosshairs.
        const tool = graph?.closest("#synthetic-preview") ? "cursor"
            : document.querySelector("#nav-tool input:checked")?.value;
        if (!["cursor", "measure"].includes(tool)) return;
        const pane = paneAt(graph, event);
        if (!pane) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        if (tool === "measure") {
            const {base, volume} = graph._fullLayout.meta.navigation;
            window.dash_clientside.set_props("ruler-click", {
                data: {base, volume, voxel: atPointer(graph, pane, event), event: ++sequence}
            });
            return;
        }
        clearTimeout(previewTimer);
        drag = {graph, plane: pane.plane, slice: pane.slice, last: null};
        move(event);
    }, true);
    document.addEventListener("pointermove", event => {
        if (!drag) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        move(event);
    }, true);
    function finish(event) {
        if (!drag) return;
        if (event.type === "pointerup") {
            event.preventDefault();
            event.stopImmediatePropagation();
            move(event);
        }
        const {graph} = drag;
        drag = undefined;
        flush();
        previewTimer = setTimeout(() => clearPreview(graph), 150);
    }
    document.addEventListener("pointerup", finish, true);
    document.addEventListener("pointercancel", finish, true);
    window.addEventListener("blur", finish);

    document.addEventListener("wheel", event => {
        if (event.ctrlKey || event.metaKey || drag || !event.deltaY) return;
        const graph = graphAt(event), pane = paneAt(graph, event);
        const nav = graph?._fullLayout?.meta?.navigation;
        if (!pane || nav.mode === "lightbox") return;
        event.preventDefault();
        event.stopImmediatePropagation();
        const now = performance.now();
        const key = [nav.base, nav.volume, pane.plane].join("|");
        if (!wheel || wheel.key !== key || now - wheel.time > 220) {
            wheel = {key, voxel: nav.voxel.slice(), delta: 0};
        }
        wheel.time = now;
        const delta = event.deltaMode === 0 ? event.deltaY / 35 : event.deltaY;
        wheel.delta += Math.max(-4, Math.min(4, delta));
        const steps = Math.trunc(wheel.delta);
        if (!steps) return;
        wheel.delta -= steps;
        wheel.voxel[pane.plane] = clamp(wheel.voxel[pane.plane] + steps, nav.shape[pane.plane] - 1);
        queue(graph, wheel.voxel.slice());
    }, {capture: true, passive: false});
})();
</script>
"""
