#target aftereffects
// After Effects 2025 / ExtendScript (ES3). No extensions or expression engine required.
(function () {
    function check(ok, message) {
        if (!ok) { throw new Error(message); }
    }

    // ExtendScript does not reliably expose JSON.parse in a fresh AE session.
    // Parse data only. Never execute expressions or scripts from the manifest.
    function parseJSON(text) {
        var index = 0;
        var tokens = /\s*("(?:[^"\\\x00-\x1f]|\\(?:["\\\/bfnrt]|u[0-9a-fA-F]{4}))*"|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|[\[\]{}:,])/g;
        function fail() { throw new Error("JSON 清单格式错误，字符 " + (index + 1)); }
        function next() {
            tokens.lastIndex = index;
            var m = tokens.exec(text);
            if (!m || m.index !== index) { fail(); }
            index = tokens.lastIndex;
            return m[1];
        }
        function unquote(token) {
            if (token.charAt(0) !== '"') { fail(); }
            return token.slice(1, -1).replace(/\\(u[0-9a-fA-F]{4}|.)/g, function (raw, code) {
                if (code.length === 5) { return String.fromCharCode(parseInt(code.substr(1), 16)); }
                var map = { b: "\b", f: "\f", n: "\n", r: "\r", t: "\t" };
                return map[code] || code;
            });
        }
        function value(token, depth) {
            var a, key, separator;
            if (depth > 24) { fail(); }
            if (token === "[") {
                a = [];
                token = next();
                if (token === "]") { return a; }
                while (true) {
                    a.push(value(token, depth + 1));
                    separator = next();
                    if (separator === "]") { return a; }
                    if (separator !== ",") { fail(); }
                    token = next();
                }
            }
            if (token === "{") {
                a = {};
                token = next();
                if (token === "}") { return a; }
                while (true) {
                    key = unquote(token);
                    if (key === "__proto__" || key === "prototype" || key === "constructor" ||
                        typeof a[key] !== "undefined" || next() !== ":") { fail(); }
                    a[key] = value(next(), depth + 1);
                    separator = next();
                    if (separator === "}") { return a; }
                    if (separator !== ",") { fail(); }
                    token = next();
                }
            }
            if (token.charAt(0) === '"') { return unquote(token); }
            if (token === "true") { return true; }
            if (token === "false") { return false; }
            if (token === "null") { return null; }
            if (!isFinite(Number(token))) { fail(); }
            return Number(token);
        }
        var result = value(next(), 0);
        if (/\S/.test(text.substr(index))) { fail(); }
        return result;
    }

    function load(file) {
        file.encoding = "UTF-8";
        check(file.open("r"), "无法打开清单 " + file.fsName);
        var text;
        try { text = file.read(); } finally { file.close(); }
        return parseJSON(text.replace(/^\uFEFF/, ""));
    }

    function integer(n) {
        return typeof n === "number" && isFinite(n) && Math.floor(n) === n;
    }
    function pad(n) { return (n < 10 ? "0" : "") + n; }
    function localFile(dir, path) {
        check(typeof path === "string" && path.length > 0, "缺少文件路径。");
        var file = new File(/^(?:[a-zA-Z]:[\\\/]|[\\\/])/.test(path) ? path : dir.fsName + "/" + path);
        check(file.exists, "找不到素材 " + file.fsName);
        return file;
    }
    function freshProjectFile(dir, name) {
        var stem = dir.fsName + "/" + String(name || "手机壳").replace(/[\\\/:*?"<>|\x00-\x1f]/g, "_").slice(0, 72) + "_AE";
        var f = new File(stem + ".aep"), i = 1;
        while (f.exists) { f = new File(stem + "_" + (++i) + ".aep"); }
        return f;
    }

    function validate(d, dir) {
        var i, j, q, s, files = {}, shot = 0, total = 0;
        check(d && typeof d.name === "string", "清单缺少模板名称。");
        check(integer(d.width) && integer(d.height) && Math.min(d.width, d.height) >= 4 &&
            Math.max(d.width, d.height) <= 30000 && typeof d.fps === "number" &&
            d.fps >= 1 && d.fps <= 99, "AE 合成宽高或帧率超出范围。");
        check(d.quads instanceof Array && d.quads.length > 0 && d.quads.length / d.fps <= 10800,
            "缺少逐帧轨迹，或原片时长超过 AE 上限。");
        for (i = 0; i < d.quads.length; i++) {
            q = d.quads[i];
            if (q === null) { continue; }
            check(q instanceof Array && q.length === 4, "四角轨迹格式错误，帧号 " + i);
            for (j = 0; j < 4; j++) {
                check(q[j] instanceof Array && q[j].length === 2 && typeof q[j][0] === "number" &&
                    typeof q[j][1] === "number", "四角坐标异常，帧号 " + i);
            }
        }
        check(d.segments instanceof Array && d.segments.length > 0, "清单没有可用片段。");
        for (i = 0; i < d.segments.length; i++) {
            s = d.segments[i];
            check(s && typeof s.name === "string" && integer(s.start) && integer(s.end) &&
                s.start >= 0 && s.end >= s.start && s.end < d.quads.length &&
                typeof s["double"] === "boolean" && integer(s.shot) && s.shot >= 1 &&
                (s.shot === shot || s.shot === shot + 1), "片段参数错误，序号 " + (i + 1));
            shot = s.shot;
            total += (s.end - s.start + 1) * (s["double"] ? 2 : 1);
        }
        check(total / d.fps <= 10800, "成片长度超过 AE 上限。");
        files.video = localFile(dir, d.video);
        files.artwork = localFile(dir, d.artwork);
        if (d.background) { files.background = localFile(dir, d.background); }
        var keys = ["surface", "foreground", "repair", "occlusion"], k;
        for (i = 0; i < keys.length; i++) {
            k = keys[i];
            if (d.masks && d.masks[k]) { files[k] = localFile(dir, d.masks[k]); }
        }
        return files;
    }

    function transform(layer, prop) {
        return layer.property("ADBE Transform Group").property("ADBE " + prop);
    }
    function place(comp, source, label, frames, start) {
        var layer = comp.layers.add(source), t = (start || 0) * comp.frameDuration;
        layer.name = label;
        layer.startTime = t;
        layer.inPoint = t;
        layer.outPoint = t + frames * comp.frameDuration;
        layer.quality = LayerQuality.BEST;
        return layer;
    }
    function fit(layer, w, h, cover) {
        var sx = 100 * w / layer.source.width, sy = 100 * h / layer.source.height;
        if (cover) { sx = sy = Math.max(sx, sy); }
        transform(layer, "Anchor Point").setValue([layer.source.width / 2, layer.source.height / 2]);
        transform(layer, "Position").setValue([w / 2, h / 2]);
        transform(layer, "Scale").setValue([sx, sy]);
    }
    function addMatte(comp, layer, source, label, n) {
        var m = place(comp, source, label, n, 0);
        fit(m, comp.width, comp.height, false);
        layer.setTrackMatte(m, TrackMatteType.LUMA);
        m.enabled = false;
    }
    function pin(comp, layer, quads) {
        var times = [], points = [[], [], [], []], order = [0, 1, 3, 2];
        var onTimes = [], opacity = [], previous = -1, now, q, i, j, time;
        transform(layer, "Anchor Point").setValue([0, 0]);
        transform(layer, "Position").setValue([0, 0]);
        for (i = 0; i < quads.length; i++) {
            q = quads[i];
            time = i * comp.frameDuration;
            now = q === null ? 0 : 100;
            if (now !== previous) {
                onTimes.push(time);
                opacity.push(now);
                previous = now;
            }
            if (!q) { continue; }
            times.push(time);
            // AE Corner Pin orders the lower two points LL, LR, unlike our clockwise data.
            for (j = 0; j < 4; j++) { points[j].push(q[order[j]]); }
        }
        var alpha = transform(layer, "Opacity");
        if (onTimes.length === 1) {
            alpha.setValue(opacity[0]);
        } else {
            alpha.setValuesAtTimes(onTimes, opacity);
            for (i = 1; i <= alpha.numKeys; i++) {
                alpha.setInterpolationTypeAtKey(i, KeyframeInterpolationType.HOLD);
            }
        }
        if (!times.length) { return; }
        var effect = layer.property("ADBE Effect Parade").addProperty("ADBE Corner Pin");
        check(effect, "AE 未能添加内置四角定位效果。");
        for (j = 0; j < 4; j++) {
            effect.property(j + 1).setValuesAtTimes(times, points[j]);
        }
    }

    // Precompositions cannot use the native video-only Pixel Motion switch.
    // Duplicate a stretched layer, sampling the next frame only on odd output frames.
    // The second layer has no audio, and both layers stop on the last source frame.
    function doubleSegment(comp, source, n) {
        var bottom = place(comp, source, "前帧 · 200% 时长", n, 0);
        bottom.stretch = 200;
        bottom.startTime = 0;
        bottom.inPoint = 0;
        bottom.outPoint = 2 * n * comp.frameDuration;
        bottom.frameBlendingType = FrameBlendingType.NO_FRAME_BLEND;
        if (n === 1) { return; }
        var top = bottom.duplicate();
        top.name = "后帧 · 奇数帧混合 50%";
        if (top.hasAudio) { top.audioEnabled = false; }
        top.startTime = -comp.frameDuration;
        top.inPoint = 0;
        top.outPoint = (2 * n - 1) * comp.frameDuration;
        transform(top, "Opacity").setValue(50);
    }

    function build(project, d, files) {
        var w = d.width, h = d.height, n = d.quads.length, fps = d.fps;
        var root = project.items.addFolder(d.name || "手机壳模板");
        function folder(name) {
            var item = project.items.addFolder(name);
            item.parentFolder = root;
            return item;
        }
        var edits = folder("01 换图与背景"), pinFolder = folder("02 全片跟踪与遮罩");
        var cuts = folder("03 片段"), shots = folder("04 镜头"), media = folder("05 原始素材");
        function comp(parent, name, length, width, height) {
            var item = project.items.addComp(name, width || w, height || h, 1, length / fps, fps);
            item.duration = length * item.frameDuration;
            item.parentFolder = parent;
            return item;
        }
        function footage(file, name, sequence, timed) {
            if (!file) { return null; }
            var opt = new ImportOptions(file);
            opt.importAs = ImportAsType.FOOTAGE;
            opt.sequence = sequence && n > 1;
            if (opt.sequence) { opt.forceAlphabetical = false; }
            var item = project.importFile(opt);
            item.name = name;
            item.parentFolder = media;
            if (timed && n > 1) {
                check(!item.mainSource.isStill, name + " 应为视频或连续序列。");
                item.mainSource.conformFrameRate = fps;
                check(Math.round(item.duration / item.frameDuration) >= n,
                    name + " 帧数不足，请核对清单及编号。");
            }
            return item;
        }
        var video = footage(files.video, "原片", false, true);
        var art = footage(files.artwork, "图案原图", false, false);
        var bg = footage(files.background, "背景原图", false, false);
        var surface = footage(files.surface, "壳面范围", true, true);
        var finger = footage(files.occlusion, "手指遮挡", true, true);
        var fore = footage(files.foreground, "前景分离", true, true);
        var repair = footage(files.repair, "修补 RGBA", true, true);
        if (repair && repair.mainSource.hasAlpha) { repair.mainSource.alphaMode = AlphaMode.STRAIGHT; }
        var design = comp(edits, "替换图案 945 × 1890", n, 945, 1890);
        fit(place(design, art, "替换或调整图案", n, 0), 945, 1890, false);
        var background = comp(edits, "替换背景", n);
        if (bg) { fit(place(background, bg, "替换或调整背景", n, 0), w, h, true); }
        var clean = comp(pinFolder, "原片与修补", n);
        fit(place(clean, video, "原片", n, 0), w, h, false);
        if (repair) { fit(place(clean, repair, "定位点修补", n, 0), w, h, false); }
        var main = comp(pinFolder, "贴图和四角轨迹", n);
        place(main, background, "背景", n, 0);
        var plate = place(main, clean, "原片前景", n, 0);
        if (fore && bg) { addMatte(main, plate, fore, "前景亮度遮罩", n); }
        var overlay = place(main, design, "图案 · 四角定位", n, 0);
        pin(main, overlay, d.quads);
        if (surface) { addMatte(main, overlay, surface, "壳面亮度遮罩", n); }
        if (finger) {
            var front = place(main, clean, "还原手指", n, 0);
            if (front.hasAudio) { front.audioEnabled = false; }
            addMatte(main, front, finger, "手指亮度遮罩", n);
        }
        function join(parent, name, parts) {
            var length = 0, i, cursor = 0;
            for (i = 0; i < parts.length; i++) { length += parts[i].frames; }
            var joined = comp(parent, name, length);
            for (i = 0; i < parts.length; i++) {
                place(joined, parts[i].item, parts[i].item.name, parts[i].frames, cursor);
                cursor += parts[i].frames;
            }
            return { item: joined, frames: length };
        }
        var sequence = [], parts = [], i, s, length, label, trimmed, layer, ready;
        for (i = 0; i < d.segments.length; i++) {
            s = d.segments[i];
            label = pad(i + 1) + " · " + s.name;
            length = s.end - s.start + 1;
            trimmed = comp(cuts, label + (s["double"] ? " · 原速" : ""), length);
            layer = place(trimmed, main, "源帧 " + s.start + "–" + s.end, length, 0);
            layer.startTime = -s.start * trimmed.frameDuration;
            layer.outPoint = trimmed.duration;
            layer.inPoint = 0;
            ready = trimmed;
            if (s["double"]) {
                ready = comp(cuts, label + " · 两倍时长", 2 * length);
                doubleSegment(ready, trimmed, length);
                length *= 2;
            }
            parts.push({ item: ready, frames: length });
            if (i + 1 === d.segments.length || d.segments[i + 1].shot !== s.shot) {
                sequence.push(join(shots, "镜头 " + pad(s.shot), parts));
                parts = [];
            }
        }
        return join(root, "00 成片 · " + d.name, sequence).item;
    }

    function run() {
        check(parseFloat(app.version) >= 23, "需要 After Effects 23.0 及以上，建议使用 2025。");
        var filter = File.fs === "Windows" ? "JSON:*.json,All files:*.*" : undefined;
        var file = File.openDialog("选择模板制作器导出的 manifest.json", filter, false);
        if (!file) { return; }
        var d = load(file), files = validate(d, file.parent);
        var project = app.project || app.newProject();
        var saveNew = !project.file && !project.numItems;
        if (!saveNew && !confirm("当前有项目，是否只将模板添加到现有项目？\n将不自动保存。若要单独生成 AEP，请取消并新建空白项目后重新运行。")) {
            return;
        }
        var result;
        app.beginUndoGroup("建立手机壳模板");
        try { result = build(project, d, files); }
        finally { app.endUndoGroup(); }
        result.openInViewer();
        if (saveNew) {
            var destination = freshProjectFile(file.parent, d.name);
            project.save(destination);
            alert("已创建可编辑项目\n" + destination.fsName + "\n请保留清单所在目录的全部素材。");
        } else {
            alert("模板已加入当前项目。请使用“另存为”保存新项目。");
        }
    }
    try { run(); }
    catch (error) { alert("建立手机壳模板时发生错误\n" + error.toString() + "\n脚本行号 " + error.line); }
}());
