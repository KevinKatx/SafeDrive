// Global variables for camera functionality
let video = null;
let stream = null;
let isDetecting = false;
let isCameraInitializing = false; // Prevent multiple simultaneous initializations
let lastPosition = null;
let lastTimestamp = null;
const updateInterval = 500; // 500 ms
let detectionInterval = null;
let lastSpeedCalculationTime = 0;
let inputName;   // e.g. "input.1" or whatever your Python sess.get_inputs()[0].name returned
let outputName; 
let session;

// --- ALERT SOUND & SETTINGS LOGIC ---
let alertSettings = {
    volume: 0.8,
    enableSound: true,
    enableVibration: true,
    speedLimit: 80 // default speed limit in km/h
};

function loadAlertSettings() {
    const saved = localStorage.getItem('alertSettings');
    if (saved) {
        alertSettings = { ...alertSettings, ...JSON.parse(saved) };
    }
    // Apply to UI
    const vol = document.getElementById('alertVolume');
    if (vol) vol.value = Math.round(alertSettings.volume * 100);
    const snd = document.getElementById('enableSoundAlerts');
    if (snd) snd.checked = alertSettings.enableSound;
    const vib = document.getElementById('enableVibrationAlerts');
    if (vib) vib.checked = alertSettings.enableVibration;
    const spd = document.getElementById('speedLimitInput');
    if (spd) spd.value = alertSettings.speedLimit;
    applyAlertSettings();
}

function saveAlertSettings() {
    localStorage.setItem('alertSettings', JSON.stringify(alertSettings));
    applyAlertSettings();
}

function applyAlertSettings() {
    const audio = document.getElementById('alertSound');
    if (audio) audio.volume = alertSettings.volume;
}

function playAlert() {
    if (alertSettings.enableSound) {
        const audio = document.getElementById('alertSound');
        if (audio) {
            audio.currentTime = 0;
            audio.play();
        }
    }
    if (alertSettings.enableVibration && navigator.vibrate) {
        navigator.vibrate([300, 100, 300]);
    }
}

// --- SETTINGS EVENT HANDLERS ---
document.addEventListener('DOMContentLoaded', () => {
    loadAlertSettings();
    const vol = document.getElementById('alertVolume');
    if (vol) vol.addEventListener('input', e => {
        alertSettings.volume = e.target.value / 100;
        applyAlertSettings();
    });
    const snd = document.getElementById('enableSoundAlerts');
    if (snd) snd.addEventListener('change', e => {
        alertSettings.enableSound = e.target.checked;
    });
    const vib = document.getElementById('enableVibrationAlerts');
    if (vib) vib.addEventListener('change', e => {
        alertSettings.enableVibration = e.target.checked;
    });
    const spd = document.getElementById('speedLimitInput');
    if (spd) spd.addEventListener('input', e => {
        alertSettings.speedLimit = parseInt(e.target.value) || 0;
    });
    const saveBtn = document.getElementById('saveSettings');
    if (saveBtn) saveBtn.addEventListener('click', saveAlertSettings);
});

async function loadModel() {
    // Load the ONNX model as a binary
    window.resolveLocalFileSystemURL(
        cordova.file.applicationDirectory + "www/models/drowsiness_modelV4_quant.onnx",
        (fileEntry) => {
        fileEntry.file((file) => {
            const reader = new FileReader();
            reader.onloadend = async function () {
            const arrayBuffer = this.result;
            session = await ort.InferenceSession.create(arrayBuffer);
            inputName  = session.inputNames[0];   // e.g. "input.1" or whatever your Python sess.get_inputs()[0].name returned
            outputName = session.outputNames[0]; // <-- use the buffer
            console.log("Model loaded!");
            // now you can run session.run(...)
            };
            reader.readAsArrayBuffer(file);
        });
        },
        (error) => {
        console.error("Failed to load ONNX model:", error);
        }
    );
  
}

// Wait for Cordova to load
document.addEventListener("deviceready", onDeviceReady, false);
document.addEventListener("DOMContentLoaded", onDOMContentLoaded);

function onDeviceReady() {
    console.log("Device is ready");
    initializeApp();
}

function onDOMContentLoaded() {
    console.log("DOM fully loaded");
    initializeApp();
}

function initializeApp() {
    console.log("Initializing app...");
    initializeElements();
    setupEventListeners();
    checkAndRequestPermissionsForStartup();
    loadModel();
}

function initializeElements() {
    video = document.getElementById("videoElement");
    console.log("Video element found:", !!video);
}

function setupEventListeners() {
    const startButton = document.getElementById("startDrowsinessDetection");
    const stopButton = document.getElementById("stopDrowsinessDetection");
    const startTrackingBTN = document.getElementById("startSpeedTracking");
    const stopTrackingBTN = document.getElementById("stopSpeedTracking");

    if (startButton) {
        startButton.addEventListener("click", startDetection);
    }
    if (stopButton) {
        stopButton.addEventListener("click", stopDetection);
    }

    if (startTrackingBTN) {
        startTrackingBTN.addEventListener("click", startSpeedTracking);
    }
    if (stopTrackingBTN) {
        stopTrackingBTN.addEventListener("click", stopSpeedTracking);
    }
}

async function checkAndRequestPermissionsForStartup() {
    try {
        const hasCameraPermission = await checkAndRequestPermissions("CAMERA");

        if (!hasCameraPermission) {
            throw new Error("Camera permission denied. Please grant access.");
        }

        console.log("All permissions granted at startup.");
    } catch (error) {
        console.error("Startup permission error:", error);
        showPermissionAlert(error.message);
    }
}


// Driver Drowsiness Image Processing //
 // e.g. "Identity:0"

// 2) A preprocess function that matches your Colab `preprocess_image()` exactly
function preprocessImageToNHWC1(imageData) {
  // Colab: img = img.resize((224,224)).convert('L'); normalized to [0,1]; shape [1,224,224,1]
  const W = 224, H = 224;
  const canvas = document.createElement("canvas");
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext("2d");
  ctx.putImageData(imageData, 0, 0);
  // drawImage(canvas, …) is unnecessary since putImageData already painted it at W×H
  const grayData = ctx.getImageData(0, 0, W, H).data;
  
  // build Float32Array of length W*H*1
  const float32 = new Float32Array(W * H);
  for (let i = 0; i < W * H; ++i) {
    const o = i * 4;
    // all channels equal since L mode in Python
    float32[i] = grayData[o] / 255.0;
  }
  // reshape to [1,224,224,1] → NHWC
  return float32;
}

// 3) Cast to float16 exactly like `img_tensor.astype(np.float16)`
function float32ToFloat16Buffer(f32) {
  const f16 = new Uint16Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    const bits = new DataView(new ArrayBuffer(4));
    bits.setFloat32(0, f32[i], false);
    const x = bits.getUint32(0, false);
    const s = (x >> 16) & 0x8000;
    let e = ((x >> 23) & 0xff) - 112;
    let m = x & 0x7fffff;
    if (e <= 0) {
      if (e < -10) {
        f16[i] = s;
        continue;
      }
      m = (m | 0x800000) >> (1 - e);
      f16[i] = s | (m >> 13);
    } else if (e === 143) {
      if (m) {
        f16[i] = s | 0x7e00; // nan
      } else {
        f16[i] = s | 0x7c00; // inf
      }
    } else {
      if (e > 30) {
        f16[i] = s | 0x7c00; // overflow → inf
      } else {
        f16[i] = s | (e << 10) | (m >> 13);
      }
    }
  }
  return f16;
}

// 4) Full predictDrowsiness, wired up exactly like your Colab run()
async function predictDrowsiness() {
  if (!session || !video) return;
  const driverStatus = document.getElementById("driverStatus");

  // capture and preprocess
  const canvas = document.createElement("canvas");
  canvas.width = 224; canvas.height = 224;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, 224, 224);
  const imgData = ctx.getImageData(0, 0, 224, 224);

  // (a) build float32 gray array
  const float32 = preprocessImageToNHWC1(imgData);
  console.log("🛠 raw float32 slice:", float32.slice(0, 10));

  // (b) cast to float16
  const float16 = float32ToFloat16Buffer(float32);
  console.log("🛠 raw float16 slice:", Array.from(float16).slice(0, 10));

  // (c) make tensor [1,224,224,1]
  const inputTensor = new ort.Tensor("float16", float16, [1, 224, 224, 1]);

  // run inference
  try {
    const feeds = { [inputName]: inputTensor };
    const res = await session.run(feeds);
    const outArr = res[outputName].data;        // this should now be actual float16 output cast back to JS number
    console.log("🛠 model output array:", Array.from(outArr));

    // decision
    const [awakeScore, drowsyScore] = outArr;
    const isDrowsy = drowsyScore > awakeScore;
    driverStatus.innerHTML = `<span class="status-dot"></span>Driver Status: ${isDrowsy ? "Drowsy 🥱" : "Alert ✅"}`;
    if (isDrowsy) playAlert();
    console.log("Driver Status:", isDrowsy ? "Drowsy" : "Alert");
  } catch (e) {
    console.error("Inference error:", e);
  }
}
  




// DRIVER DROWSINESS Actions//

async function startDetection() {
    if (isDetecting) return;

    try {
        // Check camera permissions
        const hasCameraPermission = await checkAndRequestPermissions("CAMERA");

        if (!hasCameraPermission) {
            throw new Error("Camera permission denied. Please grant access.");
        }

        // Add a short delay to ensure the permission is fully processed
        await new Promise((resolve) => setTimeout(resolve, 500));

        // Initialize camera
        await initializeCamera();

        // Update UI
        document.getElementById("cameraPlaceholder").style.display = "none";
        video.style.display = "block";
        updateStatus("Monitoring...");
        isDetecting = true;

        startMonitoringLoop();
    } catch (error) {
        console.error("Start detection error:", error);
        if (error.message.includes("denied")) {
            showPermissionAlert(
                "You declined camera access. Please enable camera permissions in your app settings to use this feature."
            );
        } else {
            updateStatus(`Failed to start: ${error.message}`);
            showPermissionAlert(error.message);
        }
    }
}

async function startMonitoringLoop() {
    detectionInterval = setInterval(() => {
            predictDrowsiness();
    }, 1000); // every 3 seconds
}


async function stopDetection() {
    if (!isDetecting) return;

    try {
        // Stop prediction loop
        if (detectionInterval) {
            clearInterval(detectionInterval);
            detectionInterval = null;
        }

        // Stop camera
        if (stream) {
            stream.getTracks().forEach((track) => track.stop());
            stream = null;
        }

        // Reset UI
        video.srcObject = null;
        video.style.display = "none";
        document.getElementById("cameraPlaceholder").style.display = "flex";
        driverStatus.innerHTML = `<span class="status-dot"></span>Driver Status: N/A`; 
        updateStatus("Stopped");
        isDetecting = false;
    } catch (error) {
        console.error("Stop detection error:", error);
        updateStatus(`Error while stopping: ${error.message}`);
    }
}

async function checkAndRequestPermissions(permissionType) {
    if (typeof cordova !== "undefined" && cordova.plugins && cordova.plugins.permissions) {
        // Cordova environment
        const permissions = cordova.plugins.permissions;
        const permission = permissions[permissionType];
        if (!permission) {
            console.error("Unknown permission type:", permissionType);
            return false;
        }

        return new Promise((resolve) => {
            permissions.checkPermission(permission, (status) => {
                if (status.hasPermission) {
                    resolve(true);
                } else {
                    permissions.requestPermission(
                        permission,
                        (status) => {
                            // Recheck permission after requesting
                            permissions.checkPermission(permission, (newStatus) => {
                                resolve(newStatus.hasPermission);
                            });
                        },
                        () => resolve(false)
                    );
                }
            });
        });
    } else {
        // Browser environment
        console.log("Cordova permissions plugin not available, assuming browser environment");

        try {
            if (permissionType === "CAMERA") {
                const stream = await navigator.mediaDevices.getUserMedia({ video: true });
                stream.getTracks().forEach((track) => track.stop());
                return true;
            }
        } catch (err) {
            console.error(`${permissionType} permission error in browser:`, err);

            // Handle permission denial explicitly
            if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
                console.warn("User denied camera permission.");
                return false;
            }

            return false;
        }
    }
}

async function initializeCamera() {
    if (isCameraInitializing) {
        console.warn("Camera is already initializing. Skipping duplicate attempt.");
        return;
    }

    isCameraInitializing = true;

    try {
        console.log("Initializing camera...");

        // Stop any existing stream
        if (stream) {
            stream.getTracks().forEach((track) => track.stop());
            stream = null;
        }

        let cameraStream = null;

        try {
            cameraStream = await navigator.mediaDevices.getUserMedia({
                video: {
                    facingMode: { exact: "user" },
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                },
            });
            console.log("Front camera access succeeded");
        } catch (err) {
            console.warn("Front camera access failed, trying default camera:", err);
            cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
            console.log("Default camera access succeeded");
        }

        if (!cameraStream) {
            throw new Error("Failed to initialize camera after multiple attempts");
        }

        // Set the video source
        video.srcObject = cameraStream;
        stream = cameraStream;

        // Handle the play() promise properly
        try {
            await video.play();
            console.log("Video playing successfully");
        } catch (playError) {
            console.error("Video play failed:", playError);
            throw new Error("Failed to play video: " + playError.message);
        }

        console.log("Camera stream obtained successfully");
    } catch (error) {
        console.error("Camera initialization error:", error);
        throw new Error("Failed to initialize camera: " + error.message);
    } finally {
        isCameraInitializing = false;
    }
}

function updateStatus(message) {
    const statusBox = document.getElementById("drowsinessStatus");
    if (statusBox) {
        statusBox.innerHTML = `<span class="status-dot"></span>Status: ${message}`;
    }
    console.log("Status update:", message);
}

function showPermissionAlert(message) {
    const permissionAlert = document.getElementById("permissionAlert");
    if (permissionAlert) {
        permissionAlert.textContent = message;
        permissionAlert.style.display = "flex";
    }
}

// SPEED LIMITER //

let watchID = null;


function onLocationUpdate(position) {
    const currentTime = new Date().getTime();

    if (lastPosition && currentTime - lastSpeedCalculationTime >= updateInterval) {
        const lat1 = lastPosition.coords.latitude;
        const lon1 = lastPosition.coords.longitude;
        const time1 = lastTimestamp;

        const lat2 = position.coords.latitude;
        const lon2 = position.coords.longitude;
        const time2 = position.timestamp;

        const distance = haversine(lat1, lon1, lat2, lon2); // in meters
        const timeDiff = (time2 - time1) / 1000; // convert ms to seconds

        if (timeDiff > 0) {
            const speedMps = distance / timeDiff;
            const speedKph = speedMps * 3.6;

            console.log("Speed:" ,speedKph.toFixed(2) ,"km/h");
            document.getElementById("speedometer").innerHTML = speedKph.toFixed(2) + " km/h";
            if (alertSettings.speedLimit && speedKph > alertSettings.speedLimit) {
                playAlert();
            }
        }

        lastSpeedCalculationTime = currentTime;
    }

    lastPosition = position;
    lastTimestamp = position.timestamp;
}

function onError(error) {
    console.error('Error getting location:', error.message);
}

// Haversine formula
function haversine(lat1, lon1, lat2, lon2) {
    const R = 6371000; // Earth radius in meters
    const toRad = (x) => x * Math.PI / 180;

    const dLat = toRad(lat2 - lat1);
    const dLon = toRad(lon2 - lon1);
    const a = Math.sin(dLat / 2) ** 2 +
              Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) *
              Math.sin(dLon / 2) ** 2;
    const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));

    return R * c;
}

 // 0.5 seconds

function startSpeedTracking() {
    if (watchID !== null) {
        // Already tracking
        return;
    }

    watchID = navigator.geolocation.watchPosition(onLocationUpdate, onError, {
        enableHighAccuracy: true,
        timeout: 10000,
        maximumAge: 0
    });

    console.log("Speed tracking started");
    document.getElementById("trackStatus").innerHTML = "Tracking Status: Started"
}

function stopSpeedTracking() {
    if (watchID !== null) {
        navigator.geolocation.clearWatch(watchID);
        watchID = null;
        console.log("Speed tracking stopped");
        document.getElementById("trackStatus").innerHTML = "Tracking Status: Stopped"
    }
}