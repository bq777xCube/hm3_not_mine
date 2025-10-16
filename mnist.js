// mnist.js — TinyMNIST (лёгкий, 0 MB) + опционально RealMNIST (тяжёлый)
class TinyDigitsData {
    // облегчённый набор: 2000 train / 400 test
    constructor(trainN = 2000, testN = 400) {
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
          for (let px=0; px<28*28; px++) imgs[i*28*28 + px] = id[px*4] / 255;
          labels.fill(0, i*10, i*10+10);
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
      const rot = (Math.random() - 0.5) * 0.35;
      const tx  = (Math.random() - 0.5) * 6;
      const ty  = (Math.random() - 0.5) * 6;
      const blur = Math.random() * 0.8;
  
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
  
      const id = ctx.getImageData(0,0,28,28);
      for (let i=0;i<id.data.length;i+=4) {
        const v = id.data[i];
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
      return { xs: tf.tensor4d(this.trainImages,[this.NUM_TRAIN_ELEMENTS,28,28,1]),
               labels: tf.tensor2d(this.trainLabels,[this.NUM_TRAIN_ELEMENTS,this.NUM_CLASSES]) };
    }
    getTestData(num=this.NUM_TEST_ELEMENTS) {
      return { xs: tf.tensor4d(this.testImages.slice(0,this.IMAGE_SIZE*num),[num,28,28,1]),
               labels: tf.tensor2d(this.testLabels.slice(0,this.NUM_CLASSES*num),[num,this.NUM_CLASSES]) };
    }
    async #loadSpriteMulti(){ for(const u of [this.PRIMARY_IMAGES,this.FALLBACK_IMAGES]){ try{ return await this.#loadSprite(u);}catch(e){console.warn('[MNIST] sprite',u,e);} } throw new Error('MNIST sprite failed');}
    async #loadLabelsMulti(){ for(const u of [this.PRIMARY_LABELS,this.FALLBACK_LABELS]){ try{ return await this.#loadLabels(u);}catch(e){console.warn('[MNIST] labels',u,e);} } throw new Error('MNIST labels failed');}
    #loadLabels(url){ return fetch(url,{cache:'no-cache',mode:'cors'}).then(r=>{if(!r.ok)throw new Error(`HTTP ${r.status}`);return r.arrayBuffer();}).then(b=>new Uint8Array(b));}
    #loadSprite(url){
      return new Promise((resolve,reject)=>{
        const img=new Image(); img.crossOrigin='anonymous';
        img.onload=()=>{
          try{
            const chunk=5000, canvas=document.createElement('canvas'), ctx=canvas.getContext('2d',{willReadFrequently:true});
            canvas.width=img.width; canvas.height=chunk;
            const buf=new ArrayBuffer(this.NUM_DATASET_ELEMENTS*this.IMAGE_SIZE*4);
            for(let i=0;i<this.NUM_DATASET_ELEMENTS/chunk;i++){
              const view=new Float32Array(buf, i*this.IMAGE_SIZE*chunk*4, this.IMAGE_SIZE*chunk);
              ctx.clearRect(0,0,canvas.width,canvas.height);
              ctx.drawImage(img,0,i*chunk,img.width,chunk,0,0,img.width,chunk);
              const id=ctx.getImageData(0,0,canvas.width,canvas.height);
              for(let j=0;j<id.data.length/4;j++) view[j]=id.data[j*4]/255;
            }
            resolve({ imageDataBuffer: buf });
          }catch(err){ reject(err); }
        };
        img.onerror=()=>reject(new Error('Image load failed '+url));
        img.src=url;
      });
    }
  }
  
  // фабрика для приложения
  window.getDataset = async (useReal=false) => {
    const ds = useReal ? new RealMnistData() : new TinyDigitsData(2000, 400);
    await ds.load();
    return ds;
  };
  