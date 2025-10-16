// mnist.js — robust loader with CORS + fallback mirrors + helpful errors
class MnistData {
    constructor() {
      this.IMAGE_SIZE = 28 * 28;
      this.NUM_CLASSES = 10;
      this.NUM_DATASET_ELEMENTS = 65000;     // 55k train + 10k test on sprite
      this.NUM_TRAIN_ELEMENTS = 55000;
      this.NUM_TEST_ELEMENTS = this.NUM_DATASET_ELEMENTS - this.NUM_TRAIN_ELEMENTS;
  
      // Primary (TensorFlow LearnJS)
      this.PRIMARY_IMAGES =
        'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
      this.PRIMARY_LABELS =
        'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';
  
      // Fallback (tfjs-examples mirror)
      this.FALLBACK_IMAGES =
        'https://storage.googleapis.com/tfjs-examples/mnist/data/mnist_images.png';
      this.FALLBACK_LABELS =
        'https://storage.googleapis.com/tfjs-examples/mnist/data/mnist_labels_uint8';
  
      // Third fallback (jsDelivr proxy of the same files)
      this.THIRD_IMAGES =
        'https://cdn.jsdelivr.net/gh/tensorflow/tfjs-examples@master/mnist/data/mnist_images.png';
      this.THIRD_LABELS =
        'https://cdn.jsdelivr.net/gh/tensorflow/tfjs-examples@master/mnist/data/mnist_labels_uint8';
  
      this.trainImages = null;
      this.testImages = null;
      this.trainLabels = null;
      this.testLabels = null;
    }
  
    async load() {
      const { imageDataBuffer } = await this._loadSpriteMulti();
      const labels = await this._loadLabelsMulti();
  
      const datasetBytesView = new Float32Array(imageDataBuffer);
      this.trainImages = datasetBytesView.slice(0, this.IMAGE_SIZE * this.NUM_TRAIN_ELEMENTS);
      this.testImages = datasetBytesView.slice(this.IMAGE_SIZE * this.NUM_TRAIN_ELEMENTS);
      this.trainLabels = labels.slice(0, this.NUM_CLASSES * this.NUM_TRAIN_ELEMENTS);
      this.testLabels = labels.slice(this.NUM_CLASSES * this.NUM_TRAIN_ELEMENTS);
    }
  
    async _loadSpriteMulti() {
      for (const url of [this.PRIMARY_IMAGES, this.FALLBACK_IMAGES, this.THIRD_IMAGES]) {
        try { return await this._loadSprite(url); }
        catch (e) { console.warn('[MNIST] sprite failed for', url, e); }
      }
      throw new Error('All MNIST sprite sources failed (network/CORS blocked).');
    }
  
    async _loadLabelsMulti() {
      for (const url of [this.PRIMARY_LABELS, this.FALLBACK_LABELS, this.THIRD_LABELS]) {
        try { return await this._loadLabels(url); }
        catch (e) { console.warn('[MNIST] labels failed for', url, e); }
      }
      throw new Error('All MNIST label sources failed (network/CORS blocked).');
    }
  
    _loadLabels(url) {
      return fetch(url, { cache: 'no-cache', mode: 'cors' })
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
          return r.arrayBuffer();
        })
        .then((buf) => new Uint8Array(buf));
    }
  
    _loadSprite(url) {
      return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous'; // IMPORTANT for canvas getImageData
        img.onload = () => {
          try {
            const chunkSize = 5000; // 65k / 5k = 13 chunks
            const canvas = document.createElement('canvas');
            const ctx = canvas.getContext('2d', { willReadFrequently: true });
            canvas.width = img.width;
            canvas.height = chunkSize;
  
            const datasetBytesBuffer = new ArrayBuffer(this.NUM_DATASET_ELEMENTS * this.IMAGE_SIZE);
  
            for (let i = 0; i < this.NUM_DATASET_ELEMENTS / chunkSize; i++) {
              const viewChunk = new Float32Array(
                datasetBytesBuffer,
                i * this.IMAGE_SIZE * chunkSize,
                this.IMAGE_SIZE * chunkSize
              );
  
              ctx.clearRect(0, 0, canvas.width, canvas.height);
              ctx.drawImage(
                img, 0, i * chunkSize, img.width, chunkSize,
                0, 0, img.width, chunkSize
              );
  
              const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
              for (let j = 0; j < imageData.data.length / 4; j++) {
                viewChunk[j] = imageData.data[j * 4] / 255;
              }
            }
  
            resolve({ imageDataBuffer: datasetBytesBuffer });
          } catch (err) {
            reject(err);
          }
        };
        img.onerror = () => reject(new Error('Image load failed for ' + url));
        img.src = url; // set src AFTER handlers & crossOrigin
      });
    }
  
    getTrainData() {
      const xs = tf.tensor4d(this.trainImages, [this.NUM_TRAIN_ELEMENTS, 28, 28, 1]);
      const labels = tf.tensor2d(this.trainLabels, [this.NUM_TRAIN_ELEMENTS, this.NUM_CLASSES]);
      return { xs, labels }; // labels unused by autoencoder, kept for completeness
    }
  
    getTestData(num = this.NUM_TEST_ELEMENTS) {
      const xs = tf.tensor4d(
        this.testImages.slice(0, this.IMAGE_SIZE * num),
        [num, 28, 28, 1]
      );
      const labels = tf.tensor2d(
        this.testLabels.slice(0, this.NUM_CLASSES * num),
        [num, this.NUM_CLASSES]
      );
      return { xs, labels };
    }
  }
  
  window.MnistData = MnistData;
  