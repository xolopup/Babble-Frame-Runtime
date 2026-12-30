// Train page: recording sets, the prompted recording of the personal face training, per-step redo, the two trainers
// and the library of trained models.
'use strict';

(() => {
    const P = B.pages.train = {};
    let cameraOn = false, pictureId = '';
    let st = null, lastSpoken = '', setsKey = '', libKey = '', stepsKey = '';
    const PHASES = { prep: 'Get ready', relax: 'Relax', ramp: 'Now', hold: 'Hold it', release: 'Relax again' };

    const act = async (action, msg) => {
        try {
            await B.api('POST', 'api/train', { action });
            if (msg) B.toast(msg);
        } catch (e) { B.fail(e); }
        load();
    };

    P.init = () => {
        B.$('tr-all').onclick = () => act('record_all', 'Recording every step that is not optional');
        B.$('tp-skip').onclick = () => act('skip');
        B.$('tp-picture').onerror = () => { B.$('tp-picture-box').hidden = true; };
        B.$('tp-camera').onerror = () => { if (cameraOn) { camera(false); setTimeout(() => { if (st && st.phase !== 'idle') camera(true); }, 2000); } };
        B.$('tr-missing').onclick = () => act('record_missing', 'Recording the missing steps');
        B.$('tr-poor').onclick = () => {
            const ids = (st ? st.steps : []).filter((s) => s.recorded && !s.checking && (s.other_side || (s.judged && s.quality < 0.4))).map((s) => s.id);
            if (!ids.length) { B.toast('No unclear steps'); return; }
            act('record:' + ids.join(','), `Recording ${ids.length} steps again`);
        };
        // Recording sets. An empty name lets the runtime pick a dated one.
        B.$('ts-pick').onchange = () => act('open_set:' + B.$('ts-pick').value);
        B.$('ts-new').onclick = () => {
            const name = prompt('Name of the new recording set (empty = a dated name). New takes go to it; the open set is kept.', '');
            if (name !== null) act('new_set:' + name.trim());
        };
        B.$('ts-copy').onclick = () => {
            const name = prompt(`Save a copy of "${st.set}" as:`, '');
            if (name !== null) act('copy_set:' + name.trim());
        };
        B.$('ts-rename').onclick = () => {
            const name = prompt(`Rename "${st.set}" to:`, st.set);
            if (name !== null && name.trim() && name.trim() !== st.set) act('rename_set:' + name.trim());
        };
        B.$('ts-delete').onclick = () => {
            if (confirm(`Delete the recording set "${st.set}" and all its takes? Models trained from it stay in the library.`)) act('delete_set:' + st.set);
        };
        B.$('tl-thisset').onchange = () => { libKey = ''; render(); };
        B.$('tp-stop').onclick = () => act('stop', 'Stopped; earlier takes are kept');
        B.$('ta-train').onclick = () => act('adapt', 'Adapting to your face on the headset');
        B.$('ta-cancel').onclick = () => act('cancel_adapt');
        B.$('ta-use').onclick = () => (st.active_adapted ? act('use_builtin_model', 'Back to the built-in model') : act('use_adapted', 'Using the adapted model'));
        B.$('tc-train').onclick = () => act('train_and_use_correction');
        B.$('tc-train-only').onclick = () => act('train_correction');
        B.$('tc-remove').onclick = () => act('remove_correction', 'Correction off');
        B.$('tm-setup').onclick = () => act('install_pytorch', 'Installing PyTorch on the headset');
        B.$('tm-train').onclick = () => act('train_model', 'Training started on the headset');
        B.$('tm-cancel').onclick = () => act(st.setup_running ? 'cancel_pytorch' : 'cancel_model');
        B.$('tm-use').onclick = () => (st.active_addon ? act('remove_addon', 'Add-on off') : act('use_model', 'Using the add-on'));
        B.$('tm-builtin').onclick = () => act('use_builtin_model', 'Switching to the built-in model');
        try { B.$('tp-voice').checked = localStorage.getItem('babble.trainVoice') === '1'; } catch (e) { /* No storage. */ }
        B.$('tp-voice').onchange = () => { try { localStorage.setItem('babble.trainVoice', B.$('tp-voice').checked ? '1' : '0'); } catch (e) { /* No storage. */ } };
        // Slow when idle, faster while recording (for the countdown), fastest for the moving dot.
        let last = 0;
        B.poll('train', () => {
            const wait = !st || st.phase === 'idle' ? 1000 : st.dot ? 0 : 250;
            if (Date.now() - last < wait - 50) return null;
            last = Date.now();
            return load();
        }, 100);
    };

    P.show = load;
    P.hide = () => camera(false);

    // The live face camera, only while a step records, so it holds no connection and costs nothing otherwise.
    async function camera(on) {
        if (on === cameraOn) return;
        cameraOn = on;
        const img = B.$('tp-camera');
        if (!on) {
            img.removeAttribute('src');
            B.$('tp-camera-box').hidden = true;
            return;
        }
        let views = [];
        try { views = (await B.get('api/camera')).views || []; } catch (e) { /* No camera preview. */ }
        const view = views.find((v) => v === 'face');
        if (!view) { cameraOn = false; return; }
        if (!cameraOn) return;
        B.$('tp-camera-box').hidden = false;
        img.src = B.url('api/camera/face.mjpg?fps=15');
    }

    function picture(id) {
        if (id === pictureId) return;
        pictureId = id;
        B.$('tp-picture-box').hidden = !id;
        if (id) B.$('tp-picture').src = B.url(`api/train/picture/${id}.png`);
    }

    async function load() {
        let r;
        try { r = await B.get('api/train'); } catch (e) {
            B.$('train-unavailable').hidden = false;
            B.$('train-main').hidden = true;
            return;
        }
        st = r;
        B.$('train-unavailable').hidden = true;
        B.$('train-main').hidden = false;
        render();
    }

    function speak(text) {
        if (!B.$('tp-voice').checked || !window.speechSynthesis || text === lastSpoken) return;
        lastSpoken = text;
        try { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(text)); } catch (e) { /* No speech. */ }
    }

    function render() {
        const recording = st.phase !== 'idle';
        B.$('train-prompt').hidden = !recording;
        camera(recording && B.active === 'train');
        if (recording) {
            picture(st.step_id);
            const dot = B.$('tp-dot');
            dot.hidden = !st.dot;
            if (st.dot) {   // The guide circle of the picture: radius 110 of 320 around the centre.
                dot.style.left = 50 + st.dot.x * 34.4 + '%';
                dot.style.top = 50 - st.dot.y * 34.4 + '%';
            }
            B.$('tp-caption').textContent = st.dot ? 'Follow the dot (like a mirror)' : 'Do this (like a mirror)';
            B.$('tp-phase').textContent = st.phase === 'hold' && st.dot ? 'Follow the dot' : st.phase === 'hold' && st.step_id === 'jaw_wave' ? 'Follow the bar' : st.phase === 'hold' && st.step_id === 'talk' ? 'Keep talking' : PHASES[st.phase] || st.phase;
            B.$('tp-instr').textContent = st.phase === 'relax' || st.phase === 'release' ? 'Relax your face' : st.instruction;
            B.$('tp-step').textContent = st.step_label;
            B.$('tp-queue').textContent = `step ${st.queue_pos} of ${st.queue_len}`;
            B.$('tp-left').textContent = st.phase_left_s.toFixed(1) + ' s';
            B.$('tp-bar').style.width = (st.label * 100).toFixed(0) + '%';
            B.$('tp-frames').hidden = st.frames_ok;
            speak(st.phase === 'prep' ? 'Next: ' + st.instruction : st.phase === 'ramp' ? 'Now' : st.phase === 'release' ? 'Relax' : lastSpoken);
        } else {
            lastSpoken = '';
        }
        for (const id of ['tr-all', 'tr-missing', 'tr-poor', 'tc-train', 'tc-train-only', 'tm-train']) B.$(id).disabled = recording || st.cnn_running || st.adapt_running;
        for (const id of ['ts-pick', 'ts-new', 'ts-copy']) B.$(id).disabled = recording;
        B.$('ts-rename').disabled = recording || st.set === 'default';
        B.$('ts-delete').disabled = recording || st.set === 'default';
        B.$('tr-session').textContent = st.set;
        B.$('ts-base').textContent = modelName(st.base_model);
        renderSets();
        renderLibrary(recording);
        const main = st.steps.filter((s) => !s.optional), extra = st.steps.filter((s) => s.optional && s.recorded).length;
        B.$('tr-count').textContent = `${main.filter((s) => s.recorded).length} of ${main.length} steps recorded` + (extra ? ` + ${extra} optional` : '');

        // The steps, by group, each with Record / Redo and Forget; a whole group can be redone.
        renderSteps(recording);
        renderTrainers(recording);
    }

    function renderSteps(recording) {
        const key = JSON.stringify([st.set, st.steps, recording]);
        if (key === stepsKey) return;
        stepsKey = key;
        const box = B.$('tr-steps');
        box.textContent = '';
        const groups = new Map();
        for (const s of st.steps) {
            if (!groups.has(s.group)) groups.set(s.group, []);
            groups.get(s.group).push(s);
        }
        for (const [name, steps] of groups) {
            const all = steps.every((s) => s.optional);   // A group of only optional steps records them all.
            const g = B.el('div', { class: 'train-group panel', style: { margin: 0 } });
            g.append(B.el('h3', {}, name, B.el('span', { class: 'spacer' }),
                B.el('button', { class: 'small', disabled: recording, title: all ? 'Record every step of this group' : 'Record every step of this group again (optional steps only if they have a take)',
                    onclick: () => act('record:' + steps.filter((s) => all || !s.optional || s.recorded).map((s) => s.id).join(','), `Recording ${name}`) }, steps.some((s) => s.recorded) ? 'Redo group' : 'Record group')));
            for (const s of steps) {
                const q = s.quality, none = s.checking || (!s.judged && !s.other_side);
                const qc = none ? 'none' : s.other_side ? 'poor' : q >= 0.7 ? 'good' : q >= 0.4 ? 'ok' : 'poor';
                const word = s.checking ? 'checking' : s.other_side ? 'wrong side' : !s.judged ? 'no score' : Math.round(q * 100) + '%';
                const why = s.checking ? 'Looking at this take' : s.other_side ? 'This take went to the other side. Redo it: L in the picture is your own left' :
                    !s.judged ? 'No model knows this expression yet, so nobody can tell. The take is still used' :
                    q < 0.4 ? 'No model sees this expression clearly in the take. Redo it once; if it stays low, keep it: adapting learns from it' : 'How clearly the face models see this expression in the take';
                const info = st.routine && st.routine.steps ? st.routine.steps.find((x) => x.id === s.id) : null;
                g.append(B.el('div', { class: 'train-step', title: info ? info.instruction : s.label },
                    B.el('span', { class: s.recorded ? 'ok' : 'muted' }, s.recorded ? '✓' : '·'),
                    B.el('span', {}, s.label, s.recorded ? B.el('span', { class: 'muted' }, ` ${s.samples} frames`) : s.optional ? B.el('span', { class: 'muted' }, ' optional') : ''),
                    s.recorded ? B.el('span', { class: 'q ' + qc, title: why }, word) : B.el('span'),
                    B.el('button', { class: 'small', disabled: recording, onclick: () => act('record:' + s.id) }, s.recorded ? 'Redo' : 'Record'),
                    B.el('button', { class: 'small danger', disabled: recording || !s.recorded, title: 'Delete this take', onclick: () => act('forget:' + s.id) }, '×')));
            }
            box.append(g);
        }
    }

    function renderTrainers(recording) {
        const adapted = st.models.find((m) => m.id === st.active_adapted), ab = B.$('ta-badge');
        ab.textContent = st.adapt_running ? 'working' : adapted ? 'in use' : !st.adapt_available ? 'unavailable' : st.adapted_model ? 'off' : 'not done yet';
        ab.className = 'badge ' + (st.adapt_running ? 'warn' : adapted ? 'ok' : '');
        B.$('ta-train').textContent = st.adapted_model ? 'Adapt again' : 'Adapt to my face';
        B.$('ta-train').disabled = recording || st.adapt_running || !st.adapt_available || !st.steps.some((s) => s.recorded);
        B.$('ta-cancel').hidden = !st.adapt_running;
        B.$('ta-use').textContent = adapted ? 'Turn off' : 'Use';
        B.$('ta-use').disabled = recording || st.adapt_running || (!adapted && !st.adapted_model);
        B.$('ta-barbox').hidden = !st.adapt_running;
        B.$('ta-bar').style.width = (st.adapt_progress * 100).toFixed(0) + '%';
        B.$('ta-text').textContent = st.adapt_running ? st.adapt_text : !st.adapt_available ? st.adapt_unavailable : adapted ? `in use: ${adapted.name}` : '';
        const active = st.models.find((m) => m.id === st.active_correction);
        const cb = B.$('tc-badge');
        cb.textContent = st.correction_active ? 'on' : st.correction_ready ? 'trained, off' : 'not trained';
        cb.className = 'badge ' + (st.correction_active ? 'ok' : '');
        B.$('tc-remove').disabled = !st.correction_active;
        B.$('tc-text').textContent = (active ? `in use: ${active.name}` : st.correction_active ? 'in use: a correction from an older version' : '') +
            (st.correction_ready ? `${active || st.correction_active ? ' · ' : ''}this set's newest: mean error ${st.correction_error.toFixed(3)}` : '');
        const mb = B.$('tm-badge');
        mb.textContent = st.setup_running ? 'installing PyTorch' : st.cnn_running ? 'training' : st.active_addon ? 'on' : !st.cnn_available ? 'unavailable' : st.cnn_model ? 'trained, off' : 'not trained';
        mb.className = 'badge ' + (st.cnn_running ? 'warn' : st.active_addon ? 'ok' : '');
        B.$('tm-use').textContent = st.active_addon ? 'Turn add-on off' : 'Use';
        B.$('tm-use').disabled = recording || (!st.active_addon && !st.cnn_model);
        B.$('tm-train').disabled = recording || st.cnn_running || !st.cnn_available;
        B.$('tm-setup').hidden = !st.setup_available;
        B.$('tm-setup').disabled = st.setup_running;
        B.$('tm-cancel').disabled = !st.cnn_running && !st.setup_running;
        B.$('tm-builtin').hidden = !st.base_model.startsWith('custom:');
        B.$('tm-bar').style.width = ((st.cnn_running ? st.cnn_progress : st.cnn_model ? 1 : 0) * 100).toFixed(0) + '%';
        B.$('tm-text').textContent = st.cnn_available ? st.cnn_text :
            st.setup_running || st.setup_text ? st.setup_text : st.cnn_unavailable;
        B.$('tr-message').textContent = st.message;
    }

    // "builtin:<file>" / "custom:<file>" as words; a personal model from the library by its name.
    function modelName(base) {
        if (!base) return 'unknown';
        const [kind, ...rest] = base.split(':');
        const file = rest.join(':');
        if (kind === 'builtin') return 'built-in';
        const m = /^(?:personal|adapted)-(.+)\.(?:onnx|head)$/.exec(file);
        const lib = m && st ? st.models.find((x) => x.id === m[1]) : null;
        return lib ? lib.name : file || base;
    }

    const when = (t) => t ? new Date(t * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '';

    function renderSets() {
        const key = JSON.stringify([st.set, st.sets]);
        if (key === setsKey) return;   // Rebuilding the list would close it while it is open.
        setsKey = key;
        const pick = B.$('ts-pick');
        pick.textContent = '';
        for (const s of st.sets) {
            const o = B.el('option', { value: s.name }, `${s.name} (${s.steps} steps${s.modified ? ', ' + when(s.modified) : ''})`);
            o.selected = s.name === st.set;
            pick.append(o);
        }
    }

    function renderLibrary(recording) {
        const only = B.$('tl-thisset').checked;
        const models = st.models.filter((m) => !only || m.set === st.set);
        const key = JSON.stringify([models, recording, st.cnn_running, only]);
        if (key === libKey) return;
        libKey = key;
        const rows = B.$('tl-rows');
        rows.textContent = '';
        B.$('tl-empty').hidden = models.length > 0;
        for (const m of models) {
            const isCorr = m.kind === 'correction';
            const isFull = m.kind === 'personal' || m.kind === 'adapted';
            const result = isCorr || m.kind === 'adapted' ? `error ${B.fmt(m.error_before)} → ${B.fmt(m.error_after)}` : m.kind === 'addon' ? B.el('span', { title: (m.shapes || []).join(', ') }, `${(m.shapes || []).length} shapes`) : m.val_loss ? `val loss ${B.fmt(m.val_loss, 4)}` : '';
            const notes = [];
            if (m.active) notes.push(B.el('span', { class: 'badge ok' }, 'in use'));
            const sets = st.sets.map((s) => s.name);
            rows.append(B.el('tr', { class: m.active ? 'active' : '' },
                B.el('td', { title: m.id }, m.name, ' ', ...notes),
                B.el('td', {}, isCorr ? 'correction' : m.kind === 'adapted' ? 'adapted' : isFull ? 'full model' : 'add-on'),
                B.el('td', {}, sets.includes(m.set) ? m.set : B.el('span', { class: 'muted', title: 'This set was deleted' }, m.set + ' (deleted)'),
                    B.el('div', { class: 'muted' }, `${m.steps.length} steps${m.frames ? ', ' + m.frames + ' frames' : ''}`)),
                B.el('td', {}, when(m.created)),
                B.el('td', { class: 'mono' }, result),
                B.el('td', {},
                    B.el('button', { class: 'small primary', disabled: recording || m.active || (!isCorr && m.kind !== 'adapted' && st.cnn_running),
                        onclick: () => {
                            const personalNow = /^(custom|adapted):/.test(st.base_model);
                            if (!isFull && personalNow && !confirm('This works with the built-in face model, so it switches back to it from the model in use now. Continue?')) return;
                            if (isFull && (st.correction_active || st.active_addon) && !confirm('Corrections and add-ons work with the built-in face model only, so they are turned off. Continue?')) return;
                            act('use_model:' + m.id, `Using ${m.name}`);
                        } }, 'Use'),
                    B.el('button', { class: 'small', onclick: () => {
                        const name = prompt('Name:', m.name);
                        if (name !== null && name.trim() && name.trim() !== m.name) act(`rename_model:${m.id}:${name.trim()}`);
                    } }, 'Rename'),
                    B.el('button', { class: 'small danger', disabled: m.active && isFull, title: m.active && isFull ? 'Switch to another model first' : 'Delete this model',
                        onclick: () => {
                            if (confirm(`Delete "${m.name}"? This cannot be undone.${m.active ? ' It is turned off.' : ''}`)) act('delete_model:' + m.id);
                        } }, '×'))));
        }
    }
})();
