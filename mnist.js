// mnist.js — robust loader with CORS + fallback mirrors + helpful errors
class MnistData {
    constructor() {
      this.IMAGE_SIZE = 28 * 28;
      this.NUM_CLASSES = 10;
      this.NUM_DATASET_ELEMENTS = 65000;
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
  
      this.trainImages = null;
      this.testImages = null;
      this.trainLabels = null;
      this.testLabels = null;
    }
  
    async load() {
      const { imageDataBuffer } = await this._loadSpriteWithFallback();
      const labels = await this._loadLabelsWithFallback();
  
      const datasetBytesView = new Float32Array(imageDataBuffer);
      this.trainImages = datasetBytesView.slice(0, this.IMAGE_SIZE * this.NUM_TRAIN_ELEMENTS);
      this.testImages = datasetBytesView.slice(this.IMAGE_SIZE * this.NUM_TRAIN_ELEMENTS);
      this.trainLabels = labels.slice(0, this.NUM_CLASSES * this.NUM_TRAIN_ELEMENTS);
      this.testLabels = labels.slice(this.NUM_CLASSES * this.NUM_TRAIN_ELEMENTS);
    }
  
    async _loadSpriteWithFallback() {
      try {
        return await this._loadSprite(this.PRIMARY_IMAGES);
      } catch (e1) {
        console.warn('[MNIST] Primary sprite failed:', e1);
        return await this._loadSprite(this.FALLBACK_IMAGES);
      }
    }
  
    async _loadLabelsWithFallback() {
      try {
        return await this._loadLabels(this.PRIMARY_LABELS);
      } catch (e1) {
        console.warn('[MNIST] Primary labels failed:', e1);
        return await this._loadLabels(this.FALLBACK_LABELS);
      }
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
        img.crossOrigin = 'anonymous'; // critical for canvas getImageData
        img.onload = () => {
          try {
            const chunkSize = 5000;
            const canvas = document.createElement('canvas');
            const ctx = canvas.getContext('2d', { willReadFrequently: true });
            canvas.width = img.width;
            canvas.height = chunkSize;
  
            const datasetBytesBuffer = new ArrayBuffer(this.NUM_DATASET_ELEMENTS * this.IMAGE_SIZE);
            const datasetBytesView = new Float32Array(datasetBytesBuffer);
  
            for (let i = 0; i < this.NUM_DATASET_ELEMENTS / chunkSize; i++) {
              const viewChunk = new Float32Array(
                datasetBytesBuffer,
                i * this.IMAGE_SIZE * chunkSize,
                this.IMAGE_SIZE * chunkSize
              );
  
              ctx.clearRect(0, 0, canvas.width, canvas.height);
              ctx.drawImage(
                img,
                0,
                i * chunkSize,
                img.width,
                chunkSize,
                0,
                0,
                img.width,
                chunkSize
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
        // set src AFTER handlers & crossOrigin
        img.src = url;
      });
    }
  
    getTrainData() {
      const xs = tf.tensor4d(this.trainImages, [this.NUM_TRAIN_ELEMENTS, 28, 28, 1]);
      const labels = tf.tensor2d(this.trainLabels, [this.NUM_TRAIN_ELEMENTS, this.NUM_CLASSES]);
      return { xs, labels };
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
  