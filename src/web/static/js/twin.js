import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
console.log("three.js verzija:", THREE.REVISION);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 100);
// za osebo in nad njo, malo v desno; gleda na prenosnik (miza je visoka 0.75 m)
camera.position.set(0.9, 1.65, 1.35);
camera.lookAt(0, 0.9, 0.1);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

const sky_light = new THREE.HemisphereLight(0xffffff, 0x444444, 1);
const sun_light = new THREE.DirectionalLight(0xffffff, 2);
sun_light.position.set(2, 3, 4);
scene.add(sky_light);
scene.add(sun_light);

function fit_to_window() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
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

function show_desk(gltf) {
    scene.add(gltf.scene);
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
    phone.position.copy(PHONE_ON_DESK_POSITION);
    phone.rotation.x = PHONE_ON_DESK_ROTATION[0];
    phone.rotation.y = PHONE_ON_DESK_ROTATION[1];
    scene.add(phone);

    const phone_screen = phone.getObjectByName("Screen_Telefon");
    phone_screen.material = new THREE.MeshBasicMaterial({ map: phone_texture });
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

    renderer.render(scene, camera);
    requestAnimationFrame(animate);
}

animate();
