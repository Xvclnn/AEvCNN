#AutoEncoder болон CNN харьцуулах нь:

Энэхүү repository нь `PyTorch` ашиглан `MNIST` өгөгдлийн сан дээр хэрэгжүүлсэн дүрс ангиллын хоёр өөр хандлагыг харьцуулан туршсан бие даалтын ажлыг агуулна. Төслийн үндсэн зорилго нь гүн сургалтын өөр архитектуруудын сургалтын явц, ангиллын чанар, параметрийн тоо болон inference хурдыг харьцуулан үнэлэхэд оршино.

Төсөл нь дараах хоёр үндсэн хэсгээс бүрдэнэ:

- `AE/` хавтас: Autoencoder сургаж, түүний encoder хэсгийг feature extractor болгон ашигласан ангилагч.
- `CNN Classifier/` хавтас: MNIST зураг дээр шууд сургасан convolutional neural network ангилагч.

## Төслийн бүтэц

```text
AEvCNN/
├── AE/
│   ├── AutoEncoder.ipynb
│   ├── checkpoint_epoch_10.pth
│   ├── checkpoint_epoch_20.pth
│   ├── checkpoint_epoch_30.pth
│   └── data/
├── CNN Classifier/
│   ├── CNN.ipynb
│   ├── resnet.py
│   ├── checkpoint_epoch_10.pth
│   ├── checkpoint_epoch_20.pth
│   ├── checkpoint_epoch_30.pth
│   ├── data/
│   └── MNIST/
└── README.md
```

## Хэрэгжүүлсэн ажлууд

### 1. Autoencoder-д суурилсан ангилал

`AE/AutoEncoder.ipynb` notebook-д дараах зүйлс хийгдсэн:

- `MNIST` өгөгдлийг татаж, сургалт болон тестийн багц болгон бэлтгэх.
- Convolutional autoencoder ашиглан зургийн шахсан төлөөлөл сургах.
- Сургагдсан `encoder`-ийг freeze хийж, ангилагч давхаргатай холбон цифр ангилах.
- Тестийн өгөгдөл дээр loss болон accuracy хэмжих.
- 50 жишээ зураг дээр бодит болон таамагласан ангиллыг дүрслэн харуулах.
- Latent space-г `t-SNE` аргаар 2 хэмжээст орон зайд дүрсэлж кластерын тархалтыг ажиглах.
- Сургалтын checkpoints хадгалах.

Үндсэн тохиргоонууд:

- `latent_dim = 64`
- `batch_size = 128`
- `learning_rate_ae = 4e-4`
- `learning_rate_cls = 4e-4`
- `epochs_ae = 10`
- `epochs_cls = 30`

### 2. CNN ангилагч

`CNN Classifier/CNN.ipynb` notebook-д дараах зүйлс хийгдсэн:

- Олон convolutional блок бүхий CNN загвар тодорхойлох.
- `Pad`, `RandomCrop`, `RandomHorizontalFlip`, `ColorJitter`, `RandomRotation` зэрэг augmentation аргуудыг ашиглах.
- `AdamW`, `CrossEntropyLoss`, `CosineAnnealingLR` ашиглан сургалт явуулах.
- Тестийн loss болон accuracy тооцох.
- Загварын нийт болон сургах параметрийн тоог гаргах.
- Inference хурдыг batch түвшинд хэмжих.
- 50 тест зураг дээрх таамаглалыг дүрслэн үзүүлэх
- 10 epoch тутам checkpoint хадгалах.

Нэмэлтээр `CNN Classifier/resnet.py` файлд `ResNet18`, `ResNet34`, `ResNet50`, `ResNet101`, `ResNet152` зэрэг загварын суурь хэрэгжүүлэлт орсон бөгөөд цаашдын туршилтад ашиглах боломжтой.

## Ашигласан технологи

- `Python 3`
- `PyTorch`
- `torchvision`
- `matplotlib`
- `numpy`
- `scikit-learn`
- `Jupyter Notebook`

## Орчин бэлтгэх

Шаардлагатай сангуудыг дараах командаар суулгаж болно:

```bash
pip install torch torchvision matplotlib numpy scikit-learn jupyter
```

## Ажиллуулах заавар

Репозиторийн энэ хавтас руу орж Jupyter Notebook ажиллуулна:

```bash
cd AEvCNN
jupyter notebook
```

Дараа нь дараах notebook-уудаас шаардлагатайг нээнэ:

- `AE/AutoEncoder.ipynb`
- `CNN Classifier/CNN.ipynb`

Notebook-ийн cell-үүдийг дарааллаар нь ажиллуулснаар сургалт, үнэлгээ болон дүрслэлүүд үүснэ.

## Гаралт ба үр дүн

Энэхүү төсөл нь дараах төрлийн үр дүнг гаргана:

- Сургагдсан загварын checkpoint файлууд
- Сургалтын loss-ийн графикууд
- Тестийн loss болон accuracy
- Жишээ таамаглалын дүрслэл
- Latent space-ийн кластер зураг
- Параметрийн тоо болон inference хурдын хэмжилт

## Онцлог ба давуу тал

- Нэг ижил өгөгдөл дээр хоёр өөр гүн сургалтын аргыг туршиж харьцуулах боломжтой.
- Autoencoder ашиглан feature extraction хийсэн шийдлийг тусад нь үнэлсэн.
- CNN загварт өгөгдлийн augmentation ашигласнаар ерөнхийшүүлэх чадварыг сайжруулахыг зорьсон.
- Загварын чанараас гадна хурд, параметрийн тоо зэрэг практик үзүүлэлтүүдийг авч үзсэн.

## Анхаарах зүйлс

- Өгөгдлийн сан болон зарим checkpoint файлууд repository дотор хадгалагдсан байгаа.
- `CUDA` боломжтой орчинд ажиллуулбал сургалтын хугацаа мэдэгдэхүйц богиносно.
- Notebook-д хадгалсан checkpoints нь ажиллуулсан хавтаснаас хамааран тухайн дэд хавтас дотор шинээр үүсэж болно.

## Дүгнэлт

Энэхүү бие даалтын ажлаар `MNIST` өгөгдлийн багц дээр autoencoder-д суурилсан ангилагч болон CNN ангилагчийг хэрэгжүүлж, тэдгээрийн ажиллагааг олон талаас нь харьцуулан судлах боломж бүрдүүлсэн. Уг repository нь сургалтын туршилт хийх, загваруудын ялгааг ойлгох, тайлан эсвэл танилцуулгын суурь материал болгон ашиглахад тохиромжтой.
