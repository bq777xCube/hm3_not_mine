/* app.js — MNIST denoising autoencoder, in-browser training */

let data = null;
let autoencoder = null;

const $ = (id) => document.getElementById(id);
const log = (msg) => { const el = $('log'); el.textContent += msg + '\n'; el.scrollTop = el.scrollHeight; };
const setStatus = (s) => $('status').textContent = s;

document.addEventListener('DOMContentLoaded', () => {
  // UI wiring
  $('noise').addEventListener('input', e => { $('noiseVal').textContent = (+e.target.value).toFixed(2); });
  $('useReal').addEventListener('change', e => {
    $('datasetName').textContent = e.target.checked ? 'Real MNIST' : 'TinyMNIST';
  });

  $('btnLoad').onclick = async () => {
    try {
      setStatus('loading dataset…');
      data = await window.getDataset($('useReal').checked);
      setStatus('dataset ready');
      log(`Loaded ${$('useReal').checked ? 'Real MNIST (sprite)' : 'TinyMNIST (synthetic)'}.\n` +
          `Train: ${$('useReal').checked ? '55k' : '6000'}, Test: ${$('useReal').checked ? '10k' : '1000'}.`);

      // quick self-test: draw one raw digit so you see something immediately
      const { xs: testXs } = data.getTestData(1);
      const arr = await testXs.array();
      render28(arr[0], $('noisy'));
      testXs.dispose?.();
    } catch (err) {
      console.error(err);
      setStatus('error');
      log('❌ Failed to load dataset. See console.');
    }
  };

  $('btnBuild').onclick = () => {
    autoencoder = buildAutoencoder();
    autoencoder.summary();
    log('Built CNN autoencoder.');
  };

  $('btnTrain').onclick = async () => {
    if (!data) return alert('Load dataset first.');
    if (!autoencoder) autoencoder = buildAutoencoder();

    const epochs = Math.max(1, parseInt($('epochs').value, 10) || 5);
    const batchSize = Math.max(16, parseInt($('batch').value, 10) || 256);
    const sigma = parseFloat($('noise').value);

    setStatus('preparing tensors…');
    const { xs } = data.getTrainData();           // clean images (0..1)
    const xNoisy = addGaussianNoise(xs, sigma);   // noisy inputs

    setStatus('training…');
    autoencoder.compile({ optimizer: tf.train.adam(1e-3), loss: 'binaryCrossentropy' });

    const history = await autoencoder.fit(xNoisy, xs, {
      epochs,
      batchSize,
      shuffle: true,
      validationSplit: 0.05,
      callbacks: {
        onEpochEnd: (e, logs) => setStatus(`epoch ${e + 1}/${epochs} — loss ${logs.loss.toFixed(4)} val ${logs.val_loss?.toFixed(4)}`)
      }
    });

    xs.dispose?.(); xNoisy.dispose?.();
    log('Training done. Last val_loss: ' + (history.history.val_loss?.at(-1)?.toFixed(4) ?? 'n/a'));
    setStatus('trained');
  };

  $('btnTest').onclick = async () => {
    if (!data) return alert('Load dataset first.');
    if (!autoencoder) return alert('Build/Train or Load the model first.');

    clearCanvases();
    const sigma = parseFloat($('noise').value);

    const N = 5;
    const { xs: testXs } = data.getTestData(1000); // N<=1000 for TinyMNIST
    const idxs = randomUnique(N, 0, testXs.shape[0]-1);
    const chosen = tf.gather(testXs, tf.tensor1d(idxs, 'int32'));

    const noisy = addGaussianNoise(chosen, sigma);
    const preds = tf.tidy(() => autoencoder.predict(noisy));

    const noisyArr = await noisy.array();
    const denArr  = await preds.array();

    for (let i = 0; i < N; i++) {
      render28(noisyArr[i], $('noisy'));
      render28(denArr[i], $('denoised'));
    }

    chosen.dispose?.(); noisy.dispose?.(); preds.dispose?.(); testXs.dispose?.();
    setStatus('tested 5 random samples');
  };

  $('btnSave').onclick = async () => {
    if (!autoencoder) return alert('Nothing to save.');
    await autoencoder.save('indexeddb://mnist-denoiser');
    log('Saved model to indexeddb://mnist-denoiser');
  };

  $('btnLoadModel').onclick = async () => {
    autoencoder = await tf.loadLayersModel('indexeddb://mnist-denoiser');
    log('Loaded model from IndexedDB.');
    setStatus('model loaded');
  };

  $('btnClear').onclick = () => { clearCanvases(); $('log').textContent = ''; setStatus('idle'); };
});

// ===== helpers =====
function randomUnique(n, min, max) { const s=new Set(); while (s.size<n) s.add(Math.floor(Math.random()*(max-min+1))+min); return [...s]; }
function addGaussianNoise(x, sigma=0.4) { return tf.tidy(() => x.add(tf.randomNormal(x.shape, 0, sigma)).clipByValue(0,1)); }

function buildAutoencoder() {
  const input = tf.input({shape:[28,28,1]});
  let x = tf.layers.conv2d({filters:16, kernelSize:3, activation:'relu', padding:'same'}).apply(input);
  x = tf.layers.maxPooling2d({poolSize:2, padding:'same'}).apply(x);
  x = tf.layers.conv2d({filters:32, kernelSize:3, activation:'relu', padding:'same'}).apply(x);
  x = tf.layers.maxPooling2d({poolSize:2, padding:'same'}).apply(x);
  x = tf.layers.conv2d({filters:32, kernelSize:3, activation:'relu', padding:'same'}).apply(x);
  x = tf.layers.conv2dTranspose({filters:32, kernelSize:3, strides:2, activation:'relu', padding:'same'}).apply(x);
  x = tf.layers.conv2dTranspose({filters:16, kernelSize:3, strides:2, activation:'relu', padding:'same'}).apply(x);
  const output = tf.layers.conv2d({filters:1, kernelSize:3, activation:'sigmoid', padding:'same'}).apply(x);
  return tf.model({inputs:input, outputs:output});
}

function render28(img2d, container) {
  const c = document.createElement('canvas'); c.width = 28; c.height = 28;
  const ctx = c.getContext('2d'); const imageData = ctx.createImageData(28,28);
  for (let i=0;i<28*28;i++) {
    const v = Math.round((img2d[Math.floor(i/28)][i%28][0]) * 255);
    imageData.data[i*4+0]=v; imageData.data[i*4+1]=v; imageData.data[i*4+2]=v; imageData.data[i*4+3]=255;
  }
  ctx.putImageData(imageData,0,0); container.appendChild(c);
}
function clearCanvases(){ $('noisy').innerHTML=''; $('denoised').innerHTML=''; }
