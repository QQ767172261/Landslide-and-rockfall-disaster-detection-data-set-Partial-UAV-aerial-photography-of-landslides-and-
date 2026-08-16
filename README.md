智慧灾害识别-山体滑坡与落石灾害检测数据集
山体滑坡与落石灾害检测数据集，含7900张无人机航拍及地面实拍图像，总计17888个精准标注框。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5a69bca95c6a4c6982133ce098ea765c.png)

覆盖山地地形与道路周边场景，聚焦地质灾害对基础设施影响的视觉识别。

共2个标签类别：landslide（滑坡）共7765个标注，分布于7066张图像中；rockfall（落石）共10123个标注，分布于2251张图像中。

YOLO格式即拿即用，已划分训练验证测试集，解压即可对接训练流程。

适合地质灾害监测、道路巡检、遥感图像分析等科研与项目场景。


# 山体滑坡与落石灾害检测数据集
## 数据集信息表
|项目|详情|
| ---- | ---- |
|数据集名称|山体滑坡与落石灾害检测数据集|
|图像总数量|7900张（无人机航拍+地面实拍）|
|总标注框数量|17888个|
|标注格式|YOLO格式，已划分训练/验证/测试集|
|类别数量|2类|
|采集场景|山地地形、道路周边，地质灾害基础设施影响识别|
|类别标注统计|landslide(滑坡)：7066张图像，7765个标注<br>rockfall(落石)：2251张图像，10123个标注|
|适用场景|地质灾害监测、道路巡检、遥感图像分析、科研项目训练|

## 关键词
山体滑坡，落石，地质灾害，无人机航拍，道路灾害巡检，遥感目标检测，灾害应急，YOLO数据集

## 数据集yaml配置 rockslide.yaml
```yaml
nc: 2
names:
  0: landslide
  1: rockfall

train: ./datasets/rock_slide/images/train
val: ./datasets/rock_slide/images/val
test: ./datasets/rock_slide/images/test
```

## YOLOv11简易训练代码 train_rock_slide.py
```python
from ultralytics import YOLO

if __name__ == "__main__":
    #加载预训练权重
    model = YOLO("yolo11n.pt")

    train_res = model.train(
        data="rockslide.yaml",
        epochs=70,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        patience=10,
        conf=0.25,
        iou=0.45,
        project="geological_disaster",
        name="landslide_rockfall_exp"
    )

    #模型评估
    metric = model.val()
    print(f"mAP50:{metric.box.map50}, mAP50‑95:{metric.box.map}")

    #推理测试
    model.predict(
        source="./test_imgs",
        save=True,
        conf=0.3
    )
```

## PyQt5简易推理GUI代码 rock_slide_gui.py
```python
import sys
import cv2
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from ultralytics import YOLO

class GeoDisasterWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("山体滑坡落石灾害检测系统")
        self.resize(1100,750)
        self.model = YOLO("./weights/best.pt")

        self.img_label = QLabel()
        self.img_label.setFixedSize(600,550)
        self.btn_img = QPushButton("打开图片检测")
        self.btn_img.clicked.connect(self.open_img)

        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["序号","目标类别","置信度","坐标框"])

        left_layout = QVBoxLayout()
        left_layout.addWidget(self.img_label)
        left_layout.addWidget(self.table)

        right_layout = QVBoxLayout()
        right_layout.addWidget(self.btn_img)

        main_layout = QHBoxLayout()
        main_layout.addLayout(left_layout)
        main_layout.addLayout(right_layout)

        w = QWidget()
        w.setLayout(main_layout)
        self.setCentralWidget(w)

    def open_img(self):
        file_path,_ = QFileDialog.getOpenFileName(self,"选择灾害图片","","*.jpg *.jpeg *.png")
        if not file_path:
            return
        result = self.model.predict(source=file_path,conf=0.3,save=False)[0]
        img = cv2.imread(file_path)
        img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        self.table.setRowCount(0)

        for idx,box in enumerate(result.boxes):
            cls_name = result.names[int(box.cls)]
            conf = float(box.conf)
            x1,y1,x2,y2 = map(int,box.xyxy[0])
            cv2.rectangle(img,(x1,y1),(x2,y2),(255,0,0),2)
            cv2.putText(img,f"{cls_name}:{conf:.2f}",(x1,y1-6),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0),1)

            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row,0,QTableWidgetItem(str(idx+1)))
            self.table.setItem(row,1,QTableWidgetItem(cls_name))
            self.table.setItem(row,2,QTableWidgetItem(f"{conf:.2f}"))
            self.table.setItem(row,3,QTableWidgetItem(f"[{x1},{y1},{x2},{y2}]"))

        qimage = QImage(img.data,img.shape[1],img.shape[0],QImage.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimage).scaled(self.img_label.size(),Qt.KeepAspectRatio))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = GeoDisasterWindow()
    win.show()
    sys.exit(app.exec_())
```

### 环境安装
```bash
pip install ultralytics opencv-python pyqt5
```

## 备选数据集标题
**中文**
1. 无人机航拍山体滑坡落石地质灾害YOLO检测数据集
2. 山地道路周边滑坡‑落石灾害目标检测数据集（7900张）
3. 面向道路地质巡检滑坡落石灾害视觉检测数据集


