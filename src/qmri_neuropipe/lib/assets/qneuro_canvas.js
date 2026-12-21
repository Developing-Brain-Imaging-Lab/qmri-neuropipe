/* qNeuro GPU slice canvas: applies Python-built display specs to NiiVue (assets/niivue.umd.js).
 * Python decides what is shown; this file only draws it and reports cursor moves back.
 * Slice changes, window/level drags, zoom and 3D rotation stay in the browser.
 * Linked views (one small NiiVue per layer) follow the cursor in the browser too; the
 * drawn ROI is posted to the server after each stroke for live ROI statistics. */
(() => {
    "use strict";
    const SLICE = {AXIAL: 0, MULTIPLANAR: 3, RENDER: 4};
    const DRAG = {contrast: 1, measurement: 2, pan: 3, slicer3D: 4, crosshair: 8, windowing: 9};
    const MAX_LINKED = 6;  // Each panel is a WebGL context; browsers allow about 16.
    const S = {nv: null, canvas: null, attached: null, key: null, loading: null, spec: null,
               colormaps: new Set(), synced: null, pending: null, timer: null, sequence: 0,
               active: false, wanted: null, vectors: new WeakSet(),
               drawing: {mode: "pen", value: 1, size: 1, active: false},
               roiSignature: null, roiTimer: null, roiSequence: 0};
    const L = {views: [], key: null, building: null, build: null};  // Linked views.
    const byId = (id) => document.getElementById(id);
    const setProps = (id, props) => window.dash_clientside?.set_props?.(id, props);
    const clamp = (value, max) => Math.max(0, Math.min(max, value));
    const status = (text) => { const node = byId("nv-status"); if (node) node.textContent = text || ""; };

    function ensure() {
        const canvas = byId("nv-canvas");
        if (!canvas || !window.niivue?.Niivue) return null;
        if (S.nv && S.canvas === canvas) return S.nv;
        const nv = new window.niivue.Niivue({
            backColor: [0.063, 0.078, 0.106, 1], crosshairColor: [0.44, 0.85, 0.79, 0.9], crosshairWidth: 0.25,
            crosshairWidthUnit: "percent",
            show3Dcrosshair: true, isColorbar: false, dragAndDropEnabled: false, loadingText: "",
            logLevel: "error", isOrientationTextVisible: true, multiplanarShowRender: 0, centerMosaic: true,
            clipPlaneHotKey: "", cycleClipPlaneHotKey: "", viewModeHotKey: "", tileMargin: 4,
            multiplanarPadPixels: 6, textHeight: 0.04,
        });
        S.nv = nv; S.canvas = canvas; S.key = null; S.colormaps = new Set(); S.gamma = null; S.shading = null;
        S.meshKey = undefined; S.meshProps = new Map();
        S.attached = nv.attachToCanvas(canvas);
        nv.onLocationChange = onLocation;
        nv.onIntensityChange = onIntensity;
        nv.onDrawingChanged = drawingVolume;
        // Windowing drags do not raise onIntensityChange; save the result when the right button is released.
        canvas.addEventListener("mouseup", (event) => {
            if (event.button === 2) setTimeout(() => onIntensity(nv.volumes[0]), 0);
        });
        return nv;
    }

    const multiply = (m, v) => [0, 1, 2].map((r) => m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3]);

    // Cursor: NiiVue -> Dash. Coalesced like the classic canvas so dragging never floods the server.
    function onLocation(location, source = S.nv) {
        const grid = S.spec?.grid;
        if (!grid || !location?.mm) return;
        syncLinked(location.mm, source);
        const voxel = multiply(grid.inverse, location.mm).map((value, axis) => clamp(Math.round(value), grid.shape[axis] - 1));
        const key = voxel.join(",");
        if (key === S.synced) return;
        S.synced = key;
        if (S.spec.view.mode === "ortho" && S.spec.view.planes.length < 3) orthoMosaic(location.mm);
        S.pending = {base: grid.base, volume: grid.frame, voxel, event: ++S.sequence};
        if (S.timer === null) S.timer = setTimeout(flush, 45);
    }

    function flush() {
        S.timer = null;
        if (S.pending) setProps("viewer-nav", {data: S.pending});
        S.pending = null;
    }

    // Right-drag window/level on the base image is saved as exact base bounds.
    function onIntensity(volume) {
        const shown = S.spec?.volumes?.[0];
        if (!S.nv || !volume || volume !== S.nv.volumes[0] || !shown) return;
        if (volume.cal_min === shown.cal_min && volume.cal_max === shown.cal_max) return;
        const round = (value) => Number(value.toPrecision(6));
        setProps("base-brightness", {value: 0});
        setProps("base-window", {value: 100});
        setProps("base-min", {value: round(volume.cal_min)});
        setProps("base-max", {value: round(volume.cal_max)});
    }

    // Cursor: Dash -> NiiVue.
    function position(percent) {
        S.wanted = percent;
        const nv = S.nv, grid = S.spec?.grid;
        if (!S.active || !nv || !grid || !nv.volumes.length || S.loading?.pending) return;
        const voxel = percent.map((value, axis) => Math.round((grid.shape[axis] - 1) * (value ?? 50) / 100));
        S.synced = voxel.join(",");
        const mm = multiply(grid.affine, voxel);
        nv.scene.crosshairPos = nv.mm2frac(mm);
        if (S.spec.view.mode === "ortho" && S.spec.view.planes.length < 3) orthoMosaic(mm);
        nv.drawScene();
        syncLinked(mm, nv);
    }

    function orthoMosaic(mm) {
        const view = S.spec.view;
        const tiles = view.planes.map((plane) => `${"SCA"[plane]} ${mm[plane].toFixed(2)}`);
        S.nv.setSliceMosaicString(tiles.join(view.layout === 1 ? " ; " : " "));
    }

    async function load(spec) {
        const nv = S.nv, previous = S.loading;
        const task = {pending: true};
        status("Loading images…");
        task.done = (async () => {
            if (previous) await previous.done;  // NiiVue loads one volume list at a time.
            try {
                await nv.loadVolumes(spec.volumes.map((entry) => ({
                    url: entry.url, name: entry.name, colormap: entry.colormap || "gray", opacity: entry.opacity,
                    cal_min: entry.cal_min, cal_max: entry.cal_max, frame4D: entry.frame4D || 0,
                })));
                status("");
                return true;
            } catch (error) {
                status("The GPU canvas could not open these images. Switch to Classic. " + (error?.message || ""));
                S.key = null;
                return false;
            } finally {
                task.pending = false;
            }
        })();
        return task;
    }

    // One volume's display. ``modulation`` is the index of the brightness source for vector layers, or -1.
    function styleVolume(nv, volume, entry, modulation) {
        volume.opacity = entry.opacity;
        volume.colorbarVisible = Boolean(entry.colorbar);
        if (entry.vector) {
            // loadImgV1 converts the image in place, so convert each loaded volume once.
            if (!S.vectors.has(volume)) {
                if (volume.loadImgV1()) S.vectors.add(volume);
                else status(`${entry.name}: vector display needs three frames (x, y, z).`);
            }
            volume.modulationImage = modulation >= 0 ? modulation : null;
            return;
        }
        if (entry.labels) {
            volume.setColormapLabel(entry.labels);
        } else {
            volume.colormapLabel = null;
            volume.colormap = entry.colormap;
            // Linked-only panels leave the range to NiiVue (robust automatic limits).
            if (entry.cal_min !== undefined) volume.cal_min = entry.cal_min;
            if (entry.cal_max !== undefined) volume.cal_max = entry.cal_max;
        }
        volume.colormapNegative = entry.negative || "";
        if ((volume.nFrame4D || 1) > 1 && volume.frame4D !== (entry.frame4D || 0)) {
            nv.setFrame4D(volume.id, Math.min(entry.frame4D || 0, volume.nFrame4D - 1));
        }
    }

    function style(spec) {
        const nv = S.nv;
        spec.volumes.forEach((entry, index) => {
            const volume = nv.volumes[index];
            if (!volume) return;
            const source = entry.modulate ? spec.volumes.findIndex((other) => other.url === entry.modulate) : -1;
            styleVolume(nv, volume, entry, source);
        });
        nv.opts.isV1SliceShader = spec.volumes.some((entry) => entry.vector && entry.lines);
        nv.opts.isColorbar = spec.volumes.some((entry) => entry.colorbar);
        nv.setAtlasOutline(spec.view.outline ? 1 : 0);  // Also refreshes the GL volumes.
    }

    // Surfaces and streamlines: reload only when files or surface overlays change; restyle otherwise.
    async function meshes(spec) {
        const nv = S.nv, list = spec.meshes || [];
        const key = list.map((mesh) => [mesh.url, ...mesh.layers.map((layer) =>
            [layer.url, layer.colormap, layer.opacity].join("~"))].join("^")).join("|");
        if (key !== S.meshKey) {
            S.meshKey = key;
            S.meshProps = new Map();
            try {
                await nv.loadMeshes(list.map((mesh) => ({
                    url: mesh.url, name: mesh.name, rgba255: mesh.rgba255, opacity: mesh.opacity,
                    visible: mesh.visible, layers: mesh.layers.map((layer) => ({...layer})),
                })));
            } catch (error) {
                S.meshKey = null;
                status("Could not open a surface or streamline file. " + (error?.message || ""));
                return;
            }
        }
        list.forEach((entry, index) => {
            const mesh = nv.meshes[index];
            if (!mesh) return;
            const props = {rgba255: entry.rgba255, opacity: entry.opacity, visible: entry.visible};
            if (entry.kind === "tract") {
                Object.assign(props, {fiberColor: entry.fiberColor, fiberRadius: entry.fiberRadius,
                                      fiberLength: entry.fiberLength, fiberDecimationStride: entry.fiberDecimationStride});
            }
            const previous = S.meshProps.get(mesh.id) || {};
            for (const [name, value] of Object.entries(props)) {
                // Each change rebuilds the mesh's GPU buffers, which is slow for large tractograms.
                if (JSON.stringify(previous[name]) !== JSON.stringify(value)) nv.setMeshProperty(mesh.id, name, value);
            }
            if (entry.kind !== "tract" && previous.shader !== entry.shader) nv.setMeshShader(mesh.id, entry.shader);
            S.meshProps.set(mesh.id, {...props, shader: entry.shader});
        });
        nv.setMeshThicknessOn2D(spec.view.meshSlab >= 20 ? Infinity : spec.view.meshSlab);
    }

    // ROI editing (FSLeyes edit mode / Freeview voxel edit). The drawing lives on the base grid.
    function applyDrawing() {
        const nv = S.nv, settings = S.drawing;
        if (!nv || !nv.volumes.length) return;
        const enabled = Boolean(settings.active && S.active);
        if (enabled && !nv.drawBitmap) nv.createEmptyDrawing();
        nv.setDrawingEnabled(enabled);
        const value = Math.max(1, Math.min(255, Math.round(Number(settings.value) || 1)));
        nv.setPenValue(settings.mode === "erase" ? 0 : value, settings.mode === "fill");
        nv.opts.penSize = Math.max(1, Math.min(50, Math.round(Number(settings.size) || 1)));
        drawingVolume();
    }

    function draw(settings) {
        S.drawing = {...S.drawing, ...settings};
        applyDrawing();
    }

    function drawingVolume() {
        const node = byId("draw-volume"), nv = S.nv, bitmap = nv?.drawBitmap;
        if (!node) return;
        if (!bitmap || !nv.volumes.length) { node.textContent = ""; return; }
        let count = 0, checksum = 0;
        for (let index = 0; index < bitmap.length; index++) {
            if (bitmap[index]) { count++; checksum = (checksum + (index + 1) * bitmap[index]) % 2147483647; }
        }
        const dims = nv.volumes[0].hdr?.pixDims || [1, 1, 1, 1];
        const voxel = Math.abs(dims[1] * dims[2] * dims[3]) || 1;
        node.textContent = `${count} vox · ${(count * voxel).toFixed(1)} mm³`;
        const signature = `${S.spec?.grid?.base}|${bitmap.length}|${count}|${checksum}`;
        if (signature !== S.roiSignature) {
            S.roiSignature = signature;
            clearTimeout(S.roiTimer);
            S.roiTimer = setTimeout(sendDrawing, 250);
        }
    }

    // Live ROI statistics: the server keeps the latest drawing; Dash recomputes the table (viewer_roi_stats.py).
    async function sendDrawing() {
        const nv = S.nv, base = S.spec?.grid?.base, sequence = ++S.roiSequence;
        if (!S.active || !nv?.drawBitmap || !base) return;
        try {
            let bytes = await nv.saveImage({filename: "", isSaveDrawing: true, volumeByIndex: 0});
            if (!(bytes instanceof Uint8Array)) return;
            let compressed = "0";
            if (window.CompressionStream) {
                const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("gzip"));
                bytes = new Uint8Array(await new Response(stream).arrayBuffer());
                compressed = "1";
            }
            const response = await fetch("viewer/roi-mask", {
                method: "POST", body: bytes,
                headers: {"Content-Type": "application/octet-stream", "X-Qneuro-Base": encodeURIComponent(base),
                          "X-Qneuro-Gzip": compressed},
            });
            const result = await response.json();
            if (sequence !== S.roiSequence) return;  // A newer stroke is on its way.
            if (response.ok) setProps("roi-drawn", {data: {token: result.token, base, voxels: result.voxels}});
            else setProps("roi-stats-status", {children: result.error});
        } catch (error) {
            setProps("roi-stats-status", {children: "Could not update ROI statistics. " + (error?.message || "")});
        }
    }

    async function saveDrawing() {
        const say = (text) => { const node = byId("draw-save-status"); if (node) node.textContent = text; };
        const nv = S.nv, path = byId("draw-save-path")?.value?.trim();
        const flags = [...document.querySelectorAll("#draw-save-flags input:checked")].map((box) => box.value);
        if (!S.active || !nv?.drawBitmap) return say("Draw an ROI on the GPU canvas first.");
        if (!path) return say("Enter a path ending in .nii or .nii.gz.");
        try {
            const bytes = await nv.saveImage({filename: "", isSaveDrawing: true, volumeByIndex: 0});
            if (!(bytes instanceof Uint8Array)) return say("There is no ROI to save.");
            const response = await fetch("viewer/save-roi", {
                method: "POST", body: bytes,
                headers: {"Content-Type": "application/octet-stream", "X-Qneuro-Path": encodeURIComponent(path),
                          "X-Qneuro-Base": encodeURIComponent(S.spec.grid.base),
                          "X-Qneuro-Overwrite": flags.includes("overwrite") ? "1" : "0"},
            });
            const result = await response.json();
            if (!response.ok) return say(result.error);
            say(`Saved ${result.voxels} voxels to ${result.path}`);
            if (flags.includes("open")) {
                setProps("viewer-native-picked", {data: {paths: [result.path], target: "overlays", event: Date.now()}});
            }
        } catch (error) {
            say("Could not save the ROI. " + (error?.message || ""));
        }
    }

    // ---- Linked views: one NiiVue per layer beside the main canvas, sharing the cursor in world (mm) space.
    function syncLinked(mm, source) {
        for (const panel of L.views) {
            if (panel.nv === source || !panel.ready) continue;
            panel.nv.scene.crosshairPos = panel.nv.mm2frac(mm);
            panel.nv.drawScene();
        }
        if (source !== S.nv && S.nv?.volumes.length) {
            S.nv.scene.crosshairPos = S.nv.mm2frac(mm);
            S.nv.drawScene();
        }
    }

    function dropLinked() {
        for (const panel of L.views) {
            panel.nv.gl?.getExtension("WEBGL_lose_context")?.loseContext();
        }
        L.views = [];
        const host = byId("nv-linked");
        if (host) host.replaceChildren();
    }

    async function buildLinked(spec, entries) {
        const host = byId("nv-linked"), build = {};
        dropLinked();
        L.build = build;  // A newer layer list starts its own build; this one stops at its next step.
        for (const entry of entries) {
            if (L.build !== build) return;
            const figure = document.createElement("figure");
            figure.className = "nv-linked-panel";
            const canvas = document.createElement("canvas");
            const caption = document.createElement("figcaption");
            caption.textContent = entry.name;  // textContent: file names are not markup.
            caption.title = entry.name;
            figure.append(canvas, caption);
            host.append(figure);
            const nv = new window.niivue.Niivue({
                backColor: spec.view.background, crosshairColor: spec.view.crosshairColor, crosshairWidth: 0.5,
                crosshairWidthUnit: "percent", isColorbar: false, dragAndDropEnabled: false, loadingText: "",
                logLevel: "error", isOrientationTextVisible: false, multiplanarShowRender: 0, tileMargin: 2,
                clipPlaneHotKey: "", cycleClipPlaneHotKey: "", viewModeHotKey: "", textHeight: 0.05,
            });
            const panel = {nv, entry, ready: false, colormaps: new Set()};
            L.views.push(panel);
            await nv.attachToCanvas(canvas);
            if (L.build !== build) return;
            nv.onLocationChange = (location) => location?.mm && onLocation(location, nv);
            try {
                await nv.loadVolumes([{url: entry.url, name: entry.name, colormap: "gray", opacity: 1,
                                       frame4D: entry.frame4D || 0}]);
                panel.ready = true;
            } catch (error) {
                caption.textContent = `${entry.name}: could not open`;
            }
        }
    }

    async function linked(spec) {
        const host = byId("nv-linked"), canvas = document.querySelector(".viewer-canvas");
        if (!host) return;
        const on = Boolean(spec.view.linked) && spec.view.mode !== "render";
        host.hidden = !on;
        canvas?.classList.toggle("is-linked", on);
        if (!on) {
            if (L.views.length) dropLinked();
            L.key = null;
            return;
        }
        const entries = [...spec.volumes, ...(spec.linkedOnly || [])].slice(0, MAX_LINKED);
        const key = entries.map((entry) => entry.url).join("|");
        if (key !== L.key) {
            L.key = key;
            L.building = buildLinked(spec, entries);
        }
        await L.building;
        if (S.spec !== spec) return;
        const sliceType = spec.view.mode === "ortho" ? SLICE.MULTIPLANAR : spec.view.sliceType;
        L.views.forEach((panel, index) => {
            const nv = panel.nv, entry = entries[index], volume = nv.volumes[0];
            if (!panel.ready || !entry || !volume) return;
            for (const [name, colormap] of Object.entries(spec.colormaps || {})) {
                if (!panel.colormaps.has(name)) { nv.addColormap(name, colormap); panel.colormaps.add(name); }
            }
            // Each panel shows its layer alone and fully opaque; vector brightness modulation stays in the main view.
            styleVolume(nv, volume, {...entry, opacity: 1, colorbar: false}, -1);
            nv.opts.isV1SliceShader = Boolean(entry.vector && entry.lines);
            nv.opts.backColor = spec.view.background;
            nv.setCrosshairColor(spec.view.crosshairColor);
            nv.setRadiologicalConvention(spec.view.radiological);
            nv.setInterpolation(spec.view.nearest);
            nv.opts.dragModePrimary = DRAG.crosshair;
            if (spec.view.mode === "ortho") nv.setMultiplanarLayout(spec.view.layout);
            nv.setSliceType(sliceType);
            nv.updateGLVolume();
        });
        if (S.nv?.volumes.length) syncLinked(S.nv.frac2mm(S.nv.scene.crosshairPos), S.nv);
    }

    function view(spec) {
        const nv = S.nv, options = spec.view;
        nv.opts.backColor = options.background;
        nv.setCrosshairColor(options.crosshairColor);
        nv.setRadiologicalConvention(options.radiological);
        nv.opts.multiplanarShowRender = options.renderTile ? 1 : 0;  // SHOW_RENDER.ALWAYS adds a 3D tile.
        nv.opts.heroImageFraction = options.mode === "ortho" && options.hero ? 0.62 : 0;
        nv.opts.heroSliceType = options.heroType ?? 0;
        nv.setClipPlane(options.clip ? [options.clipDepth, 270, 0] : [2, 0, 0]);  // Depth 2 disables clipping.
        if (S.gamma !== options.gamma) { S.gamma = options.gamma; nv.setGamma(options.gamma); }
        if (S.shading !== options.shading) {
            S.shading = options.shading;
            Promise.resolve(nv.setVolumeRenderIllumination(options.shading)).catch(() => {});
        }
        nv.setInterpolation(options.nearest);
        nv.opts.isOrientationTextVisible = options.orientation;
        nv.opts.show3Dcrosshair = options.crosshairs;
        nv.setCrosshairWidth(options.crosshairs ? 0.25 : 0);
        nv.opts.dragModePrimary = DRAG[options.primary] ?? DRAG.crosshair;
        nv.opts.dragMode = DRAG.windowing;  // Right-drag: continuous window/level (MRview, FSLeyes).
        if (options.mode === "lightbox") {
            nv.setSliceMosaicString(options.mosaic);
        } else if (options.mode === "ortho" && options.planes.length < 3) {
            // Two-plane ortho is a mosaic that follows the cursor; position() writes it.
        } else {
            nv.setSliceMosaicString("");
            if (options.mode === "ortho") nv.setMultiplanarLayout(options.hero ? 0 : options.renderTile && options.layout === 2 ? 2 : options.layout);
            nv.setSliceType(options.mode === "render" ? SLICE.RENDER : options.mode === "ortho" ? SLICE.MULTIPLANAR : options.sliceType);
        }
    }

    async function apply(spec) {
        S.spec = spec;
        const host = document.querySelector(".viewer-canvas");
        S.active = Boolean(spec && spec.engine === "gpu" && !spec.fallback && spec.volumes?.length);
        host?.classList.toggle("is-gpu", Boolean(spec && spec.engine === "gpu" && !spec.fallback));
        if (spec?.error) status(spec.error);
        if (!S.active) {
            if (L.views.length) dropLinked();
            L.key = null;
            host?.classList.remove("is-linked");
            const strip = byId("nv-linked");
            if (strip) strip.hidden = true;
            return;
        }
        const nv = ensure();
        if (!nv) {
            setTimeout(() => S.spec === spec && apply(spec), 150);
            return;
        }
        await S.attached;
        for (const [name, colormap] of Object.entries(spec.colormaps || {})) {
            if (!S.colormaps.has(name)) {
                nv.addColormap(name, colormap);
                S.colormaps.add(name);
            }
        }
        const key = spec.volumes.map((entry) => entry.url).join("|");
        let keptDrawing = null;
        if (key !== S.key) {
            // Reloading the layer list must not discard an ROI drawn on the same base image.
            const sameBase = S.key?.split("|")[0] === spec.volumes[0].url;
            keptDrawing = sameBase && nv.drawBitmap ? nv.drawBitmap.slice() : null;
            S.key = key;
            S.loading = await load(spec);
        }
        const ok = await S.loading.done;
        if (keptDrawing && ok) {
            nv.createEmptyDrawing();
            if (nv.drawBitmap?.length === keptDrawing.length) { nv.drawBitmap.set(keptDrawing); nv.refreshDrawing(true); }
        }
        if (!ok || S.spec !== spec) return;  // A newer spec applies itself.
        style(spec);
        view(spec);
        await meshes(spec);
        if (S.spec !== spec) return;
        applyDrawing();
        position(S.wanted || spec.position || [50, 50, 50]);
        await linked(spec);
    }

    // Toolbar buttons act on the GPU canvas while it is showing.
    document.addEventListener("click", (event) => {
        if (!S.active || !S.nv) return;
        const drawButton = event.target instanceof Element &&
            event.target.closest("#draw-undo, #draw-clear, #draw-save, #draw-load");
        if (drawButton) {
            const nv = S.nv;
            if (drawButton.id === "draw-undo") nv.drawUndo();
            else if (drawButton.id === "draw-clear") { nv.createEmptyDrawing(); drawingVolume(); }
            else if (drawButton.id === "draw-save") saveDrawing();
            else if (S.spec.focusUrl) {
                nv.loadDrawingFromUrl(S.spec.focusUrl).then((ok) => {
                    const node = byId("draw-save-status");
                    if (node) node.textContent = ok ? "Loaded the selected overlay for editing." :
                        "Could not load it: the overlay must share the base image's grid.";
                    drawingVolume();
                });
            }
            return;
        }
        const button = event.target instanceof Element &&
            event.target.closest("#viewer-zoom-in, #viewer-zoom-out, #viewer-reset-zoom, #viewer-snapshot");
        if (!button) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        const nv = S.nv;
        if (button.id === "viewer-snapshot") {
            nv.saveScene("qneuro-view.png");
        } else if (button.id === "viewer-reset-zoom") {
            nv.setPan2Dxyzmm([0, 0, 0, 1]);
        } else {
            const pan = Array.from(nv.scene.pan2Dxyzmm);
            pan[3] *= button.id === "viewer-zoom-in" ? 1.25 : 0.8;
            nv.setPan2Dxyzmm(pan);
        }
    }, true);

    // FSLeyes-style single-key shortcuts while the viewer is open.
    function toggleChoice(id, value) {
        const boxes = [...document.querySelectorAll(`#${id} input[type=checkbox]`)];
        const current = boxes.filter((box) => box.checked).map((box) => box.value);
        setProps(id, {value: current.includes(value) ? current.filter((item) => item !== value) : [...current, value]});
    }

    document.addEventListener("keydown", (event) => {
        if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z" && S.drawing.active && S.nv) {
            const target = event.target instanceof Element ? event.target : null;
            if (!target?.matches("input, textarea")) { event.preventDefault(); S.nv.drawUndo(); }
            return;
        }
        if (event.metaKey || event.ctrlKey || event.altKey || event.repeat) return;
        // Skip only while typing; radio buttons, checkboxes and tabs keep the shortcuts.
        const target = event.target instanceof Element ? event.target : null;
        const textInput = target?.matches("input") && !["checkbox", "radio", "range", "button"].includes(target.type);
        if (textInput || target?.closest("textarea, select, [contenteditable], .dash-dropdown")) return;
        const page = byId("viewer-view");
        if (!page || page.style.display === "none") return;
        const views = {"1": "ortho", "2": "lightbox", "3": "render", "4": "single"};
        const key = event.key.toLowerCase();
        if (views[key]) setProps("view-mode", {value: views[key]});
        else if (key === "c") toggleChoice("viewer-annotations", "cursor");
        else if (key === "t") toggleChoice("ortho-render", "render");
        else if (key === "d") setProps("nav-tool", {value: S.drawing.active ? "cursor" : "draw"});
        else if (key === "l") toggleChoice("viewer-linked", "linked");
        else if (key === "o") byId("layer-toggle")?.click();
        else if (key === "r") { byId("viewer-reset-zoom")?.click(); byId("center-cursor")?.click(); }
        else return;
        event.preventDefault();
    });

    window.qneuroCanvas = {apply, position, draw};
})();
