// mnist.js — adapted from tfjs-examples mnist data loader (MIT)
class MnistData {
    constructor() {
      this.IMAGE_SIZE = 28 * 28;
      this.NUM_CLASSES = 10;
      this.NUM_DATASET_ELEMENTS = 65000;
  
      this.NUM_TRAIN_ELEMENTS = 55000;
      this.NUM_TEST_ELEMENTS = this.NUM_DATASET_ELEMENTS - this.NUM_TRAIN_ELEMENTS;
  
      this.MNIST_IMAGES_SPRITE_PATH =
        'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
      this.MNIST_LABELS_PATH =
        'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';
  
      this.trainImages = null;
      this.testImages = null;
      this.trainLabels = null;
      this.testLabels = null;
    }
  
    async load() {
      const img = new Image();
      const promise = new Promise((resolve) => {
        img.crossOrigin = '';
        img.onload = () => resolve();
        img.src = this.MNIST_IMAGES_SPRITE_PATH;
      });
      await promise;
  
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d');
      const chunkSize = 5000;
      canvas.width = img.width;
      canvas.height = chunkSize;
  
      const datasetBytesBuffer =
        new ArrayBuffer(this.NUM_DATASET_ELEMENTS * this.IMAGE_SIZE);
      const datasetBytesView = new Float32Array(datasetBytesBuffer);
  
      for (let i = 0; i < this.NUM_DATASET_ELEMENTS / chunkSize; i++) {
        const datasetBytesViewChunk =
          new Float32Array(datasetBytesBuffer, i * this.IMAGE_SIZE * chunkSize,
            this.IMAGE_SIZE * chunkSize);
        ctx.drawImage(img, 0, i * chunkSize, img.width, chunkSize,
          0, 0, img.width, chunkSize);
  
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        for (let j = 0; j < imageData.data.length / 4; j++) {
          datasetBytesViewChunk[j] = imageData.data[j * 4] / 255;
        }
      }
  
      const labelsResponse = await fetch(this.MNIST_LABELS_PATH);
      const labels = new Uint8Array(await labelsResponse.arrayBuffer());
  
      this.trainImages = datasetBytesView.slice(0, this.IMAGE_SIZE * this.NUM_TRAIN_ELEMENTS);
      this.testImages = datasetBytesView.slice(this.IMAGE_SIZE * this.NUM_TRAIN_ELEMENTS);
      this.trainLabels = labels.slice(0, this.NUM_CLASSES * this.NUM_TRAIN_ELEMENTS);
      this.testLabels = labels.slice(this.NUM_CLASSES * this.NUM_TRAIN_ELEMENTS);
    }
  
    getTrainData() {
      const xs = tf.tensor4d(
        this.trainImages,
        [this.NUM_TRAIN_ELEMENTS, 28, 28, 1]
      );
      const labels = tf.tensor2d(
        this.trainLabels,
        [this.NUM_TRAIN_ELEMENTS, this.NUM_CLASSES]
      );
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
  