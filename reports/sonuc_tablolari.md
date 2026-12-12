# Sonuç tabloları (COCO metrikleri, %) — kaynak: reports/sonuclar_yoksay

## VisDrone test-dev

| Model | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | AR | FPS |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 17.1 | 29.5 | 17.4 | 7.8 | 26.6 | 39.5 | 26.4 | 112.9 |
| YOLOv8s + SAHI | 21.3 | 37.4 | 21.0 | 13.8 | 28.7 | 37.8 | 36.8 | 1.7 |
| Faster R-CNN + FPN | 19.1 | 34.8 | 19.0 | 9.6 | 29.0 | 39.6 | 34.1 | 11.5 |
| SSD300 | 5.3 | 10.9 | 4.6 | 0.9 | 8.2 | 18.5 | 9.9 | 42.7 |

## UAVDT test

| Model | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | AR | FPS |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 15.9 | 26.4 | 17.4 | 11.3 | 25.3 | 21.8 | 25.5 | 124.4 |
| YOLOv8s + SAHI | 15.2 | 27.3 | 15.3 | 11.3 | 23.9 | 20.8 | 32.2 | 9.6 |
| Faster R-CNN + FPN | 17.3 | 30.7 | 18.2 | 12.3 | 28.8 | 21.7 | 37.3 | 13.6 |
| SSD300 | 7.1 | 15.6 | 5.4 | 4.0 | 15.1 | 13.5 | 18.4 | 74.6 |

## VisDrone val (literatürle karşılaştırma protokolü)

| Model | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | AR | FPS |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 21.8 | 37.0 | 21.6 | 12.5 | 33.2 | 45.4 | 30.6 | 98.3 |
| YOLOv8s + SAHI | 27.3 | 47.4 | 26.6 | 21.1 | 34.8 | 43.5 | 42.5 | 2.0 |
| YOLOv8s + SAHI 640 | 26.4 | 45.8 | 25.8 | 19.2 | 34.9 | 43.9 | 40.8 | 2.5 |
| YOLOv8s + SAHI 800 | 26.8 | 45.8 | 26.6 | 18.7 | 37.1 | 45.9 | 38.9 | 4.0 |
| Faster R-CNN + FPN | 24.8 | 44.2 | 24.2 | 16.0 | 35.7 | 46.5 | 39.6 | 10.8 |
| SSD300 | 6.6 | 12.8 | 6.1 | 1.2 | 10.6 | 24.7 | 11.6 | 36.2 |

## Sınıf bazında AP – VisDrone test-dev

| Sınıf | YOLOv8s | YOLOv8s + SAHI | Faster R-CNN + FPN | SSD300 |
|---|---|---|---|---|
| pedestrian | 11.1 | 17.3 | 13.1 | 1.9 |
| people | 4.4 | 7.7 | 5.8 | 0.8 |
| bicycle | 3.6 | 6.3 | 5.6 | 0.2 |
| car | 44.7 | 50.5 | 43.6 | 19.3 |
| van | 18.0 | 26.6 | 27.2 | 5.7 |
| truck | 23.6 | 25.8 | 24.6 | 6.8 |
| tricycle | 9.1 | 11.7 | 9.8 | 1.1 |
| awning-tricycle | 8.2 | 10.0 | 9.6 | 0.5 |
| bus | 36.6 | 38.1 | 39.8 | 15.4 |
| motor | 12.0 | 18.4 | 12.2 | 0.8 |

## Sınıf bazında AP – UAVDT test

| Sınıf | YOLOv8s | YOLOv8s + SAHI | Faster R-CNN + FPN | SSD300 |
|---|---|---|---|---|
| car | 33.3 | 34.6 | 33.9 | 17.9 |
| truck | 1.1 | 1.4 | 4.9 | 0.5 |
| bus | 13.3 | 9.6 | 13.2 | 2.8 |
