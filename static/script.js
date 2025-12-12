// static/script.js
// DOM
const fileInput = document.getElementById('fileInput');
const detectBtn = document.getElementById('detectBtn');
const resultImg = document.getElementById('resultImg');

const regName = document.getElementById('regName');
const regFile = document.getElementById('regFile');
const regBtn = document.getElementById('regBtn');
const regMsg = document.getElementById('regMsg');

const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const canvas = document.getElementById('canvas'); // hidden capture
const octx = overlay.getContext('2d');
const ctx = canvas.getContext('2d');

const startBtn = document.getElementById('startWebcam');
const stopBtn = document.getElementById('stopWebcam');
const captureRegisterBtn = document.getElementById('captureRegister');
const intervalInput = document.getElementById('interval');
const status = document.getElementById('status');

let stream = null;
let running = false;

function setCanvasSizes(w, h) {
  overlay.width = w; overlay.height = h;
  canvas.width = w; canvas.height = h;
}

// DETECT upload (server returns annotated result_image)
detectBtn.onclick = async () => {
  if (!fileInput.files.length) return alert("Select an image first");
  const form = new FormData();
  form.append("file", fileInput.files[0]);

  const res = await fetch("/detect", { method: "POST", body: form });
  const data = await res.json();
  if (data.result_image) {
    resultImg.src = data.result_image;
  } else {
    alert("Server did not return an annotated image. Check server logs.");
  }
};

// Register (upload)
regBtn.onclick = async () => {
  if (!regFile.files.length) return alert("Select an image");
  if (!regName.value.trim()) return alert("Enter a name");

  const form = new FormData();
  form.append("name", regName.value.trim());
  form.append("file", regFile.files[0]);

  const res = await fetch("/register", { method: "POST", body: form });
  const data = await res.json();
  regMsg.innerText = JSON.stringify(data);
};

// Start webcam
startBtn.onclick = async () => {
  if (stream) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    await new Promise((resolve) => video.addEventListener('loadedmetadata', resolve, { once: true }));
    setCanvasSizes(video.videoWidth || 480, video.videoHeight || 360);
    running = true;
    status.innerText = "Webcam running";
    pollLoop();
  } catch (err) {
    alert("Camera error: " + err.message);
  }
};

// Stop webcam
stopBtn.onclick = () => {
  running = false;
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  octx.clearRect(0, 0, overlay.width, overlay.height);
  status.innerText = "Camera stopped";
};

// Poll loop: capture -> send -> draw
async function pollLoop() {
  if (!running) return;

  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const dataUrl = canvas.toDataURL('image/png');

  try {
    const form = new FormData();
    form.append('frame_base64', dataUrl);

    const res = await fetch('/webcam', { method: 'POST', body: form });
    const data = await res.json();

    octx.clearRect(0, 0, overlay.width, overlay.height);

    if (data.boxes && data.boxes.length > 0) {
      data.boxes.forEach((b, i) => {
        const name = (data.names && data.names[i]) ? data.names[i] : 'Unknown';
        const [x1, y1, x2, y2] = b;
        const w = x2 - x1;
        const h = y2 - y1;

        octx.strokeStyle = 'lime';
        octx.lineWidth = 2;
        octx.strokeRect(x1, y1, w, h);

        octx.fillStyle = 'lime';
        octx.font = '16px Arial';
        octx.fillText(name, x1 + 4, Math.max(y1 - 6, 12));
      });
    }
  } catch (err) {
    console.error('webcam poll error', err);
  }

  const delay = parseInt(intervalInput.value || '300');
  setTimeout(pollLoop, delay);
}

// Register current frame from webcam
captureRegisterBtn.onclick = async () => {
  if (!stream) return alert('Start webcam first');
  const name = regName.value.trim();
  if (!name) return alert('Enter a name');

  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const dataUrl = canvas.toDataURL('image/png');

  const form = new FormData();
  form.append('name', name);
  form.append('frame_base64', dataUrl);

  const res = await fetch('/register/webcam', { method: 'POST', body: form });
  const data = await res.json();
  alert(JSON.stringify(data));
};
