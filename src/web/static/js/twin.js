import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
console.log("three.js verzija:", THREE.REVISION);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x2a2d33);

const camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.1, 100);
// desno zadaj za osebo, nizje kot prej, da zasloni gledajo bolj proti kameri
camera.position.set(1.0, 1.8, 1.0);
camera.lookAt(-0.05, 0.95, -0.15);

const renderer = new THREE.WebGLRenderer({ antialias: true });

renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
// omogocanje senc da je bolj realisticno
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;   // mehkejši robovi senc
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(-0.05, 0.95, -0.15);   //tocka okoli katere se vrti - sredina mize
controls.enableDamping = true;             // smoother ustavljanje miske
controls.dampingFactor = 0.08;
controls.minDistance = 0.5;                // omejitev da ne gre preblizu mize
controls.maxDistance = 4;                  // omejitev da ne gre predalec
controls.maxPolarAngle = Math.PI * 0.48;   // omejitev da ne gre pod mizo
controls.enablePan = false; // onemogoci right click premikanje kamere
controls.update();
controls.saveState();                      // shrani pozicijo kamere za reset

// tipka R reseta
window.addEventListener("keydown", function (event) {
    if (event.key === "r" || event.key === "R") {
        camera_goal = null;
        controls.reset();
    }
});

// kje in kam gleda kamera za gumbe
const VIEWS = {
    pregled: { position: new THREE.Vector3(1.0, 1.8, 1.0), target: new THREE.Vector3(-0.05, 0.95, -0.15) },
    levi: { position: new THREE.Vector3(-0.20, 1.10, 0.26), target: new THREE.Vector3(-0.318, 1.05, -0.277) },
    desni: { position: new THREE.Vector3(0.276, 1.10, 0.271), target: new THREE.Vector3(0.319, 1.05, -0.277) },
};
let camera_goal = null;   // pogled proti kateremu se kamera vozi

const rotate_button = document.getElementById("rotate-button");

function set_auto_rotate(on) {
    controls.autoRotate = on;
    controls.autoRotateSpeed = 1.2;   //hitrost krozenja okol mize
    rotate_button.classList.toggle("active", on);
}

function go_to_view(name) {
    set_auto_rotate(false);
    camera_goal = VIEWS[name];
}

document.querySelectorAll("#views [data-view]").forEach(function (button) {
    button.addEventListener("click", function () {
        go_to_view(button.dataset.view);
    });
});

rotate_button.addEventListener("click", function () {
    camera_goal = null;
    set_auto_rotate(!controls.autoRotate);
});

// ce uporabnik sam prime kamero z misko prekine
controls.addEventListener("start", function () {
    camera_goal = null;
});

const sky_light = new THREE.HemisphereLight(0xffffff, 0x444444, 1);
const sun_light = new THREE.DirectionalLight(0xffffff, 2);
sun_light.position.set(2, 3, 4);
// nastavljanje senc
sun_light.castShadow = true;
// ostrejsa senca
sun_light.shadow.mapSize.set(2048, 2048);
// brez crtkastih artefaktov
sun_light.shadow.bias = -0.0005;
scene.add(sky_light);
scene.add(sun_light);

function fit_to_window() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
}
// omogocanje sence za vsak objekt - porebno klicati v vsakem novem prikazu objekta
function enable_shadows(object) {
    object.traverse(function (child) {
        if (child.isMesh) {
            child.castShadow = true;
            child.receiveShadow = true;
        }
    });
}

window.addEventListener("resize", fit_to_window);

// platno ima isto razmerje kot zaslon prenosnika (31.2 x 21.2 cm)
const screen_canvas = document.createElement("canvas");
screen_canvas.width = 1024;
screen_canvas.height = 696;
const ctx = screen_canvas.getContext("2d");

const screen_texture = new THREE.CanvasTexture(screen_canvas);
screen_texture.flipY = false;
screen_texture.colorSpace = THREE.SRGBColorSpace;

function draw_screen(imu, mic) {
    ctx.fillStyle = "#111";
    ctx.fillRect(0, 0, screen_canvas.width, screen_canvas.height);
    ctx.font = "bold 150px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    if (imu === "DELO") {
        ctx.fillStyle = "#1f9d55";
    } else if (imu === "TELEFON") {
        ctx.fillStyle = "#d64545";
    } else {
        ctx.fillStyle = "#9aa1ac";
    }
    ctx.fillText(imu, screen_canvas.width / 2, 230, screen_canvas.width - 80);

    if (mic === "GLASBA") {
        ctx.fillStyle = "#d97706";
    } else if (mic === "POGOVOR") {
        ctx.fillStyle = "#2563eb";
    } else {
        ctx.fillStyle = "#9aa1ac";
    }
    ctx.fillText(mic, screen_canvas.width / 2, 470, screen_canvas.width - 80);
}

draw_screen("čakam…", "");
screen_texture.needsUpdate = true;

// platni za monitorja; ekran monitorja je 53.2 x 31 cm, zato 1024 x 600
const left_canvas = document.createElement("canvas");
left_canvas.width = 2048;
left_canvas.height = 1200;
const left_ctx = left_canvas.getContext("2d");
left_ctx.scale(2, 2);
const left_texture = new THREE.CanvasTexture(left_canvas);
left_texture.flipY = false;
left_texture.colorSpace = THREE.SRGBColorSpace;
left_texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
left_texture.center.set(0.5, 0.5);
left_texture.rotation = Math.PI / 2;

const right_canvas = document.createElement("canvas");
right_canvas.width = 2048;
right_canvas.height = 1200;
const right_ctx = right_canvas.getContext("2d");
right_ctx.scale(2, 2);


const right_texture = new THREE.CanvasTexture(right_canvas);
right_texture.flipY = false;
right_texture.colorSpace = THREE.SRGBColorSpace;
right_texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
right_texture.center.set(0.5, 0.5);
right_texture.rotation = Math.PI / 2;

// ekran je v modelu zdruzen z monitorjem, zato ga najdemo po imenu materiala
function put_texture_on_screen(monitor, texture) {
    monitor.traverse(function (child) {
        if (child.isMesh && child.material.name === "Zaslon") {
            child.material = new THREE.MeshBasicMaterial({ map: texture});
        }
    });
}

const COLORS = {
    DELO: "#1f9d55",
    TELEFON: "#d64545",
    GLASBA: "#d97706",
    POGOVOR: "#2563eb",
};
const GRAY = "#9aa1ac";
const DARK = "#2a2f36";
const WHITE = "#e6e8eb";

let current_mic = null;
let current_rms = 0;
let streak = 0;   // sekunde neprekinjenega dela
// stanje beremo 4-krat na sekundo, zato streak štejemo po pravem času, ne po klicih
let last_streak_time = Date.now();

// 125 -> "02:05"
function format_time(seconds) {
    const minutes = Math.floor(seconds / 60);
    const rest = seconds % 60;
    return String(minutes).padStart(2, "0") + ":" + String(rest).padStart(2, "0");
}

function draw_left(label) {
    const c = left_ctx;
    c.fillStyle = "#111418";
    c.fillRect(0, 0, 1024, 600);
    c.textBaseline = "alphabetic";

    // glava: naslov levo, ura desno
    c.font = "bold 48px sans-serif";
    c.fillStyle = GRAY;
    c.textAlign = "left";
    c.fillText("dAI", 40, 65);
    c.textAlign = "right";
    c.fillText(new Date().toLocaleTimeString("sl-SI"), 984, 65);
    c.fillStyle = DARK;
    c.fillRect(40, 90, 944, 3);

    // aktivnost cez celo sirino, najvecje na zaslonu
    c.textAlign = "left";
    c.font = "bold 160px sans-serif";
    c.fillStyle = COLORS[label] || GRAY;
    c.fillText(label || "čakam…", 40, 250, 944);

    // zvok + trak glasnosti v isti barvi
    c.font = "bold 70px sans-serif";
    c.fillStyle = COLORS[current_mic] || GRAY;
    c.fillText(current_mic || "čakam…", 40, 350, 460);

    c.fillStyle = DARK;
    c.fillRect(520, 305, 464, 40);
    c.fillStyle = COLORS[current_mic] || GRAY;
    c.fillRect(520, 305, 464 * Math.min(current_rms * 12, 1), 40);

    // spodaj: dve veliki stevilki z majhno oznako nad njima
    c.font = "bold 48px sans-serif";
    c.fillStyle = GRAY;
    c.fillText("fokus", 40, 445);
    c.fillText("produktivnost", 560, 445);

    c.font = "bold 110px sans-serif";
    c.fillStyle = WHITE;
    c.fillText(format_time(Math.floor(streak)), 40, 560);
    c.fillStyle = COLORS.DELO;
    const total = seconds_delo + seconds_telefon;
    const productivity = total === 0 ? 0 : Math.round(seconds_delo / total * 100);
    c.fillText(productivity + " %", 560, 560);

    left_texture.needsUpdate = true;
}
const SILENCE = "#5f6670";      // barva za tisino na grafu
const HISTORY_LENGTH = 118;     // 118 stolpcev * 8 px = 944 px = sirina grafa
const history = [];             // en zapis na sekundo: { imu, mic, rms }
let last_sample_time = Date.now();
let seconds_delo = 0;
let seconds_telefon = 0;

// delez dela v zadnjih 30 sekundah do zapisa i (med 0 in 1)
function share_at(i) {
    let delo = 0;
    let total = 0;
    for (let k = Math.max(0, i - 29); k <= i; k++) {
        if (history[k].imu === "DELO") {
            delo++;
        }
        if (history[k].imu) {
            total++;
        }
    }
    if (total === 0) {
        return 0;
    }
    return delo / total;
}

// en kvadratek legende; vrne x, kjer se zacne naslednji
function draw_legend_item(c, x, color, text) {
    c.fillStyle = color;
    c.fillRect(x, 556, 32, 32);
    c.fillStyle = GRAY;
    c.textAlign = "left";
    c.fillText(text, x + 42, 587);
    return x + 42 + c.measureText(text).width + 24;
}

function draw_right() {
    const c = right_ctx;
    c.fillStyle = "#111418";
    c.fillRect(0, 0, 1024, 600);
    c.textBaseline = "alphabetic";

    // glava - naslov levo trenutni delez dela desno
    c.font = "bold 48px sans-serif";
    c.fillStyle = GRAY;
    c.textAlign = "left";
    c.fillText("Zadnji 2 min", 40, 62);

    let now_share = 0;
    if (history.length > 0) {
        now_share = share_at(history.length - 1);
    }
    c.textAlign = "right";
    c.fillStyle = COLORS.DELO;
    c.fillText(Math.round(now_share * 100) + " % dela", 984, 62);

    c.fillStyle = DARK;
    c.fillRect(40, 84, 944, 3);

    // prazen prostor levo ce se nimamo 2 minut zapisov
    const start = HISTORY_LENGTH - history.length;

    //produktivnost je bela crta od y 280 (0 %) do y 110 (100 %)
    c.setLineDash([12, 10]);
    c.strokeStyle = DARK;
    c.lineWidth = 3;
    c.beginPath();
    c.moveTo(40, 195);
    c.lineTo(984, 195);
    c.stroke();
    c.setLineDash([]);

    if (history.length > 1) {
        c.beginPath();
        for (let i = 0; i < history.length; i++) {
            const x = 40 + (start + i) * 8 + 3;
            const y = 280 - share_at(i) * 170;
            if (i === 0) {
                c.moveTo(x, y);
            } else {
                c.lineTo(x, y);
            }
        }
        c.strokeStyle = WHITE;
        c.lineWidth = 10;
        c.lineJoin = "round";
        c.stroke();
    }

    c.font = "bold 44px sans-serif";
    c.fillStyle = GRAY;
    c.textAlign = "left";
    c.fillText("produktivnost", 40, 250);

    //aktivnost - tanek trak, vsaka sekunda v barvi oznake IMU
    for (let i = 0; i < history.length; i++) {
        c.fillStyle = COLORS[history[i].imu] || DARK;
        c.fillRect(40 + (start + i) * 8, 290, 8, 44);
    }

    //glasnost - stolpci, visina je rms, barva je oznaka MIC dno je y 530
    for (let i = 0; i < history.length; i++) {
        const h = Math.max(4, Math.min(history[i].rms * 12, 1) * 170);
        c.fillStyle = COLORS[history[i].mic] || SILENCE;
        c.fillRect(40 + (start + i) * 8, 530 - h, 8, h);
    }

    // prag tisine 0.01 iz config.py preracunan na visino stolpcev
    const threshold_y = 530 - 0.01 * 12 * 170;
    c.setLineDash([12, 10]);
    c.strokeStyle = WHITE;
    c.lineWidth = 2;
    c.beginPath();
    c.moveTo(40, threshold_y);
    c.lineTo(984, threshold_y);
    c.stroke();
    c.setLineDash([]);

    c.font = "bold 44px sans-serif";
    c.fillStyle = GRAY;
    c.textAlign = "left";
    c.fillText("glasnost", 40, 400);

    // legenda - levo barve aktivnosti desno barve zvoka
    c.font = "bold 36px sans-serif";
    let x = 40;
    x = draw_legend_item(c, x, COLORS.DELO, "delo");
    x = draw_legend_item(c, x, COLORS.TELEFON, "telefon");
    x += 20;
    x = draw_legend_item(c, x, COLORS.GLASBA, "glasba");
    x = draw_legend_item(c, x, COLORS.POGOVOR, "pogovor");
    draw_legend_item(c, x, SILENCE, "tišina");

    right_texture.needsUpdate = true;
}

function show_desk(gltf) {
    scene.add(gltf.scene);
    enable_shadows(gltf.scene);
    const laptop_screen = gltf.scene.getObjectByName("Screen_Laptop");
    laptop_screen.material = new THREE.MeshBasicMaterial({ map: screen_texture });
}

let imu_label = null;
let test_label = null;

// testne tipke: 1 = DELO, 2 = TELEFON, 0 = spet v živo
window.addEventListener("keydown", function (event) {
    if (event.key === "1") {
        test_label = "DELO";
    } else if (event.key === "2") {
        test_label = "TELEFON";
    } else if (event.key === "0") {
        test_label = null;
    }
});

// 4-krat na sekundo vprašamo server za stanje in oznaki narišemo na zaslon prenosnika
async function update_state() {
    try {
        const response = await fetch("/api/state");
        const state = await response.json();

        if (state.error) {
            draw_screen("napaka", "");
            imu_label = null;
        } else if (!state.connected) {
            draw_screen("povezava prekinjena", "");
            imu_label = null;
        } else {
            // null pomeni, da model še nima stabilne oznake
            draw_screen(state.imu || "čakam…", state.mic || "čakam…");
            imu_label = state.imu;
            current_mic = state.mic;
            current_rms = state.rms || 0;
        }
    } catch (error) {
        // server ni dosegljiv, stanja ne poznamo
        draw_screen("povezava prekinjena", "");
        console.log("napaka pri branju stanja:", error);
        imu_label = null;
    }

    if (test_label) {
        draw_screen(test_label, "TEST");
    }

    screen_texture.needsUpdate = true;

    // monitorja
    const label = test_label || imu_label;

    const now = Date.now();
    if (label === "DELO") {
        streak += (now - last_streak_time) / 1000;
    } else {
        streak = 0;
    }
    last_streak_time = now;

    draw_left(label);

    // enkrat na sekundo shranimo zapis za graf in prestejemo cas
    if (now - last_sample_time >= 1000) {
        last_sample_time = now;

        history.push({ imu: label, mic: current_mic, rms: current_rms });
        if (history.length > HISTORY_LENGTH) {
            history.shift();
        }

        if (label === "DELO") {
            seconds_delo++;
        }
        if (label === "TELEFON") {
            seconds_telefon++;
        }

        draw_right();
    }

    setTimeout(update_state, 250);
}

update_state();

// deli telesa, ki jih premikamo; izhodišče vsakega je v sklepu (rama, komolec, zapestje)
const PARTS = [
    "rokaZgornjiDelR", "rokaSpodnjiDelR", "DlanR",
    "rokaZgornjiDelL", "rokaSpodnjiDelL", "DlanL",
    "Glava",
];
const parts = {};
const start_rotation = {};
const current_change = {};
let person_loaded = false;

// poze: sprememba glede na začetni položaj v radianih, [naprej-dol, zasuk okoli navpične osi]
const POSES = {
    resting: {},
    typing: {
        "rokaZgornjiDelR": [-0.07, 0.17], "rokaSpodnjiDelR": [0.48, 0], "DlanR": [-0.35, 0],
        "rokaZgornjiDelL": [-0.07, -0.17], "rokaSpodnjiDelL": [0.48, 0], "DlanL": [-0.35, 0],
        "Glava": [0.15, 0],
    },
    reaching: {
        "rokaZgornjiDelR": [0.03, -0.20], "rokaSpodnjiDelR": [0.35, 0], "DlanR": [-0.2, 0],
        "rokaZgornjiDelL": [-0.07, -0.17], "rokaSpodnjiDelL": [0.48, 0], "DlanL": [-0.35, 0],
        "Glava": [0.3, -0.35],
    },
    holding_phone: {
        "rokaZgornjiDelR": [0.28, 0.33], "rokaSpodnjiDelR": [-0.50, 0], "DlanR": [0.2, 0],
        "rokaZgornjiDelL": [-0.07, -0.17], "rokaSpodnjiDelL": [0.48, 0], "DlanL": [-0.35, 0],
        "Glava": [0.75, 0],
    },
};

function show_person(gltf) {
    const person = gltf.scene;
    enable_shadows(person);
    person.rotation.y = Math.PI;  // v Blenderju gleda v drugo smer, zasukamo za 180°
    person.position.set(0, 0, 0.35);
    scene.add(person);

    for (const name of PARTS) {
        parts[name] = person.getObjectByName(name);
        start_rotation[name] = parts[name].quaternion.clone();
        current_change[name] = [0, 0]; // zacetno stanje kot je v Blenderju
    }

    person_loaded = true;
}

function apply_pose(pose, extra = {}) {
    for (const name of PARTS) {
        const change = pose[name] || [0, 0];
        const rot = new THREE.Quaternion().setFromEuler(new THREE.Euler(change[0] + (extra[name] || 0), change[1], 0, "YXZ"));
        parts[name].quaternion.copy(rot).multiply(start_rotation[name]);
    }
}

function move_towards_pose(pose, dt, extra = {}) {
    const k = 1 - Math.exp(-dt * 6);

    for (const name of PARTS) {
        const target = pose[name] || [0, 0];
        current_change[name][0] += (target[0] - current_change[name][0]) * k;
        current_change[name][1] += (target[1] - current_change[name][1]) * k;
    }

    apply_pose(current_change, extra);
}

let phase = "resting";
let phase_time = 0;

function change_phase(new_phase) {
    phase = new_phase;
    phase_time = 0;
}

function update_phase(activity, dt) {
    phase_time += dt;

    if (activity === "TELEFON") {
        if (phase === "resting" || phase === "typing" || phase === "putting_down") {
            change_phase("picking_up");
        }

        if (phase === "picking_up" && phase_time > 0.8) {
            change_phase("holding");
        }
    } else {
        if (phase === "holding" || phase === "picking_up") {
            change_phase("putting_down");
        }

        if (phase === "putting_down" && phase_time > 0.9) {
            change_phase(activity === "DELO" ? "typing" : "resting");
        } else if (phase !== "putting_down") {
            phase = activity === "DELO" ? "typing" : "resting";
        }
    }
}

let phone = null;

const PHONE_ON_DESK_POSITION = new THREE.Vector3(0.30, 0.755, 0.02);
// [nagib okoli X, zasuk okoli Y]
const PHONE_ON_DESK_ROTATION = [0, 0.3];
const PHONE_IN_HAND_ROTATION = [0.6, 0];
const PHONE_OFFSET_FROM_HAND = new THREE.Vector3(0, 0.03, -0.06);

const phone_canvas = document.createElement("canvas");
phone_canvas.width = 128;
phone_canvas.height = 256;
const phone_ctx = phone_canvas.getContext("2d");

// izmišljen feed: štiri objave, vsaka ima sliko in dve vrstici besedila
function draw_phone_feed() {
    phone_ctx.fillStyle = "#111";
    phone_ctx.fillRect(0, 0, phone_canvas.width, phone_canvas.height);

    const picture_colors = ["#d64545", "#2563eb", "#d97706", "#1f9d55"];

    for (let i = 0; i < 4; i++) {
        const y = i * 64;

        phone_ctx.fillStyle = picture_colors[i];
        phone_ctx.fillRect(8, y + 6, 112, 36);

        phone_ctx.fillStyle = "#9aa1ac";
        phone_ctx.fillRect(8, y + 48, 90, 4);
        phone_ctx.fillRect(8, y + 55, 60, 4);
    }
}

draw_phone_feed();

const phone_texture = new THREE.CanvasTexture(phone_canvas);
phone_texture.flipY = false;
phone_texture.colorSpace = THREE.SRGBColorSpace;
phone_texture.wrapT = THREE.RepeatWrapping;

function show_phone(gltf) {
    phone = gltf.scene;
    enable_shadows(phone);
    phone.position.copy(PHONE_ON_DESK_POSITION);
    phone.rotation.x = PHONE_ON_DESK_ROTATION[0];
    phone.rotation.y = PHONE_ON_DESK_ROTATION[1];
    scene.add(phone);

    const phone_screen = phone.getObjectByName("Screen_Telefon");
    phone_screen.material = new THREE.MeshBasicMaterial({ map: phone_texture });
}

function show_monitors(gltf) {
    const monitors = gltf.scene;
    monitors.position.set(-0.32, 1.05, -0.285);
    monitors.rotation.y = 0.22;
    enable_shadows(monitors);
    scene.add(monitors);
    const right_monitor = monitors.clone();
    right_monitor.position.set(0.32, 1.05, -0.285);
    right_monitor.rotation.y = -0.08;
    scene.add(right_monitor);
    put_texture_on_screen(monitors, left_texture);
    put_texture_on_screen(right_monitor, right_texture);
}

function move_phone(dt) {
    if (phone === null) {
        return;
    }

    const k = 1 - Math.exp(-dt * 10);
    let target_position;
    let target_rotation;

    if (phase === "holding") {
        phone_texture.offset.y += dt * 0.2;
    }

    if (phase === "holding" || phase === "putting_down") {
        target_position = parts.DlanR.getWorldPosition(new THREE.Vector3()).add(PHONE_OFFSET_FROM_HAND);
        target_rotation = PHONE_IN_HAND_ROTATION;
    } else {
        target_position = PHONE_ON_DESK_POSITION;
        target_rotation = PHONE_ON_DESK_ROTATION;
    }

    phone.position.x += (target_position.x - phone.position.x) * k;
    phone.position.y += (target_position.y - phone.position.y) * k;
    phone.position.z += (target_position.z - phone.position.z) * k;

    phone.rotation.x += (target_rotation[0] - phone.rotation.x) * k;
    phone.rotation.y += (target_rotation[1] - phone.rotation.y) * k;
}

const loader = new GLTFLoader();
loader.load("/static/models/miza.glb", show_desk);
loader.load("/static/models/oseba.glb", show_person);
loader.load("/static/models/telefon.glb", show_phone);
loader.load("/static/models/monitor.glb", show_monitors);

const clock = new THREE.Clock();

function animate() {
    // sekunde od zadnjega frama cca 0.016 na 60fps
    const dt = Math.min(clock.getDelta(), 0.1);

    if (person_loaded) {
        let activity = test_label;
        if (activity === null) {
            activity = imu_label;
        }

        update_phase(activity, dt);

        if (phase === "typing") {
            const time = clock.elapsedTime;
            // podlakti in dlani migajo, leva in desna izmenično
            const typing_motion = {
                "rokaSpodnjiDelR": 0.04 * Math.sin(time * 14),
                "rokaSpodnjiDelL": 0.04 * Math.sin(time * 14 + 2),
                "DlanR": 0.12 * Math.sin(time * 10 + 1),
                "DlanL": 0.12 * Math.sin(time * 10 + 3),
            };
            move_towards_pose(POSES.typing, dt, typing_motion);
        } else if (phase === "picking_up" || phase === "putting_down") {
            move_towards_pose(POSES.reaching, dt);
        } else if (phase === "holding") {

            const time = clock.elapsedTime;
            const scrolling_motion = {
                "DlanR": 0.05 * Math.sin(time * 4.5),
                "Glava": 0.02 * Math.sin(time * 1.5),
            };
            move_towards_pose(POSES.holding_phone, dt, scrolling_motion);
        } else {
            move_towards_pose(POSES.resting, dt);
        }

        move_phone(dt);
    }
    // premikanje kamre proti izbranemu delu ce je izbran
    if (camera_goal !== null) {
        const k = 1 - Math.exp(-dt * 4);
        camera.position.lerp(camera_goal.position, k);
        controls.target.lerp(camera_goal.target, k);
        if (camera.position.distanceTo(camera_goal.position) < 0.002) {
            camera_goal = null;
        }
    }
    // posodobi kontroliranje kamere
    controls.update();

    renderer.render(scene, camera);
    requestAnimationFrame(animate);
}

animate();
