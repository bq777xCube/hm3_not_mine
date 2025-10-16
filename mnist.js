// mnist.js — provides two datasets:
// 1) TinyMNIST: synthetic 28x28 digits generated on canvas (fast, 0MB, default)
// 2) RealMNIST: optional heavy loader (needs large sprite, may be blocked)

class TinyDigitsData {
    // ~6k train, ~1k test generated in-browser
    constructor(trainN = 6000, testN = 1000) {
      this.trainN = trainN;
      this.testN  = testN;
    }
  
    async load() {
      const makeSet = (n) => {
        const imgs = new Float32Array(n * 28 * 28);
        const labels = new Uint8Array(n * 10);
        const canvas = document.createElement('canvas');
        canvas.width = 28; canvas.height = 28;
        const ctx = canvas.getContext('2d');
  
        for (let i = 0; i < n; i++) {
          const digit = Math.floor(Math.random() * 10);
          this.#drawDigit(ctx, digit);
          const id = ctx.getImageData(0,0,28,28).data;
          for (let px=0; px<28*28; px++) {
            imgs[i*28*28 + px] = id[px*4] / 255;
          }
          labels[i*10 + digit] = 1;
        }
        const xs = tf.tensor4d(imgs, [n,28,28,1]);
        const ys = tf.tensor2d(labels, [n,10]);
        return { xs, ys };
      };
  
      const train = makeSet(this.trainN);
      const test  = makeSet(this.testN);
      this.trainXs = train.xs; this.trainYs = train.ys;
      this.testXs  = test.xs;  this.testYs  = test.ys;
    }
  
    getTrainData() { return { xs: this.trainXs, labels: this.trainYs }; }
    getTestData(num = this.testN) {
      return { xs: this.testXs.slice(0, num), labels: this.testYs.slice(0, num) };
    }
  
    #drawDigit(ctx, d) {
      // random style params for variety
      const rot = (Math.random() - 0.5) * 0.35;     // radians
      const tx  = (Math.random() - 0.5) * 6;        // px
      const ty  = (Math.random() - 0.5) * 6;        // px
      const blur = Math.random() * 0.8;             // px
  
      ctx.clearRect(0,0,28,28);
      ctx.save();
      ctx.translate(14 + tx, 14 + ty);
      ctx.rotate(rot);
      ctx.filter = `blur(${blur}px)`;
      ctx.fillStyle = 'white';
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'center';
      ctx.font = '24px system-ui, Arial, sans-serif';
      ctx.fillText(String(d), 0, 2);
      ctx.restore();
  
      // normalize: dark background
      const id = ctx.getImageData(0,0,28,28);
      for (let i=0;i<id.data.length;i+=4) {
        const v = id.data[i]; // R
        id.data[i] = id.data[i+1] = id.data[i+2] = v;
        id.data[i+3] = 255;
      }
      ctx.putImageData(id,0,0);
    }
  }
  
  class RealMnistData {
    constructor() {
      this.IMAGE_SIZE = 28*28;
      this.NUM_CLASSES = 10;
      this.NUM_DATASET_ELEMENTS = 65000;
      this.NUM_TRAIN_ELEMENTS = 55000;
      this.NUM_TEST_ELEMENTS  = this.NUM_DATASET_ELEMENTS - this.NUM_TRAIN_ELEMENTS;
  
      this.PRIMARY_IMAGES = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
      this.PRIMARY_LABELS = 'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';
  
      // Raw GitHub fallback (works around some GCS blocks; may be slower)
      this.FALLBACK_IMAGES = 'https://github.com/tensorflow/tfjs-examples/raw/master/mnist/data/mnist_images.png';
      this.FALLBACK_LABELS = 'https://github.com/tensorflow/tfjs-examples/raw/master/mnist/data/mnist_labels_uint8';
    }
  
    async load() {
      const { imageDataBuffer } = await this.#loadSpriteMulti();
      const labels = await this.#loadLabelsMulti();
      const view = new Float32Array(imageDataBuffer);
      this.trainImages = view.slice(0, this.IMAGE_SIZE * this.NUM_TRAIN_ELEMENTS);
      this.testImages  = view.slice(this.IMAGE_SIZE * this.NUM_TRAIN_ELEMENTS);
      this.trainLabels = labels.slice(0, this.NUM_CLASSES * this.NUM_TRAIN_ELEMENTS);
      this.testLabels  = labels.slice(this.NUM_CLASSES * this.NUM_TRAIN_ELEMENTS);
    }
  
    getTrainData() {
      return { xs: tf.tensor4d(this.trainImages, [this.NUM_TRAIN_ELEMENTS,28,28,1]),
               labels: tf.tensor2d(this.trainLabels, [this.NUM_TRAIN_ELEMENTS,this.NUM_CLASSES]) };
    }
    getTestData(num = this.NUM_TEST_ELEMENTS) {
      return { xs: tf.tensor4d(this.testImages.slice(0,this.IMAGE_SIZE*num), [num,28,28,1]),
               labels: tf.tensor2d(this.testLabels.slice(0,this.NUM_CLASSES*num), [num,this.NUM_CLASSES]) };
    }
  
    async #loadSpriteMulti() {
      for (const url of [this.PRIMARY_IMAGES, this.FALLBACK_IMAGES]) {
        try { return await this.#loadSprite(url); }
        catch(e){ console.warn('[MNIST] sprite failed for', url, e); }
      }
      throw new Error('All MNIST sprite sources failed.');
    }
    async #loadLabelsMulti() {
      for (const url of [this.PRIMARY_LABELS, this.FALLBACK_LABELS]) {
        try { return await this.#loadLabels(url); }
        catch(e){ console.warn('[MNIST] labels failed for', url, e); }
      }
      throw new Error('All MNIST label sources failed.');
    }
    #loadLabels(url) {
      return fetch(url, { cache:'no-cache', mode:'cors' })
        .then(r => { if(!r.ok) throw new Error(`HTTP ${r.status} for ${url}`); return r.arrayBuffer(); })
        .then(buf => new Uint8Array(buf));
    }
    #loadSprite(url) {
      return new Promise((resolve,reject)=>{
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = ()=>{
          try{
            const chunkSize = 5000;
            const canvas = document.createElement('canvas');
            const ctx = canvas.getContext('2d', { willReadFrequently:true });
            canvas.width = img.width; canvas.height = chunkSize;
            const buf = new ArrayBuffer(this.NUM_DATASET_ELEMENTS * this.IMAGE_SIZE * 4);
            for (let i=0;i<this.NUM_DATASET_ELEMENTS/chunkSize;i++){
              const view = new Float32Array(buf, i*this.IMAGE_SIZE*chunkSize*4, this.IMAGE_SIZE*chunkSize);
              ctx.clearRect(0,0,canvas.width,canvas.height);
              ctx.drawImage(img, 0, i*chunkSize, img.width, chunkSize, 0, 0, img.width, chunkSize);
              const id = ctx.getImageData(0,0,canvas.width,canvas.height);
              for (let j=0;j<id.data.length/4;j++) view[j] = id.data[j*4]/255;
            }
            resolve({ imageDataBuffer: buf });
          }catch(err){ reject(err); }
        };
        img.onerror = ()=>reject(new Error('Image load failed for '+url));
        img.src = url;
      });
    }
  }
  
  // Factory the app will use:
  window.getDataset = async (useReal=false) => {
    const ds = useReal ? new RealMnistData() : new TinyDigitsData();
    await ds.load();
    return ds;
  };
  