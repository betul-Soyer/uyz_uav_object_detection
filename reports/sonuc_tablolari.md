# Sonuç tabloları (COCO metrikleri, %)

## VisDrone test-dev

| Model | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | AR | FPS |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 17.0 | 29.2 | 17.3 | 7.6 | 26.5 | 39.3 | 26.4 | 112.9 |
| YOLOv8s + SAHI | 21.0 | 36.8 | 20.9 | 13.5 | 28.6 | 37.6 | 36.8 | 1.7 |
| Faster R-CNN + FPN | 19.0 | 34.5 | 18.9 | 9.5 | 28.9 | 39.6 | 34.1 | 11.5 |
| SSD300 | 5.2 | 10.8 | 4.6 | 0.9 | 8.2 | 18.5 | 9.9 | 42.7 |

## UAVDT test

| Model | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | AR | FPS |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 15.4 | 25.5 | 16.9 | 10.4 | 25.0 | 21.8 | 25.5 | 124.4 |
| YOLOv8s + SAHI | 14.7 | 26.3 | 14.9 | 10.1 | 23.5 | 20.8 | 32.2 | 9.6 |
| Faster R-CNN + FPN | 16.8 | 29.5 | 17.7 | 11.5 | 28.1 | 21.6 | 37.3 | 13.6 |
| SSD300 | 6.8 | 14.8 | 5.3 | 3.8 | 14.6 | 13.4 | 18.4 | 74.6 |

## VisDrone val (literatürle karşılaştırma protokolü)

| Model | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | AR | FPS |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s | 21.5 | 36.4 | 21.5 | 12.2 | 33.0 | 45.4 | 30.6 | 98.3 |
| YOLOv8s + SAHI | 26.9 | 46.2 | 26.3 | 20.3 | 34.6 | 43.5 | 42.5 | 2.0 |
| YOLOv8s + SAHI 640 | 26.0 | 44.8 | 25.5 | 18.4 | 34.8 | 43.8 | 40.8 | 2.5 |
| YOLOv8s + SAHI 800 | 26.5 | 44.9 | 26.4 | 18.1 | 36.9 | 45.9 | 38.9 | 4.0 |
| Faster R-CNN + FPN | 24.4 | 43.3 | 23.9 | 15.4 | 35.4 | 46.5 | 39.6 | 10.8 |
| SSD300 | 6.5 | 12.6 | 6.1 | 1.2 | 10.6 | 24.7 | 11.6 | 36.2 |

## Sınıf bazında AP – VisDrone test-dev

| Sınıf | YOLOv8s | YOLOv8s + SAHI | Faster R-CNN + FPN | SSD300 |
|---|---|---|---|---|
| pedestrian | 11.0 | 17.0 | 12.9 | 1.9 |
| people | 4.3 | 7.5 | 5.6 | 0.8 |
| bicycle | 3.5 | 6.1 | 5.5 | 0.2 |
| car | 44.6 | 50.4 | 43.5 | 19.3 |
| van | 18.0 | 26.6 | 27.1 | 5.7 |
| truck | 23.6 | 25.8 | 24.6 | 6.8 |
| tricycle | 8.9 | 11.5 | 9.6 | 1.1 |
| awning-tricycle | 8.2 | 9.9 | 9.5 | 0.5 |
| bus | 36.6 | 38.1 | 39.7 | 15.4 |
| motor | 11.6 | 17.6 | 11.9 | 0.8 |

## Sınıf bazında AP – UAVDT test

| Sınıf | YOLOv8s | YOLOv8s + SAHI | Faster R-CNN + FPN | SSD300 |
|---|---|---|---|---|
| car | 32.6 | 33.5 | 33.0 | 17.2 |
| truck | 1.1 | 1.4 | 4.8 | 0.4 |
| bus | 12.5 | 9.3 | 12.5 | 2.7 |
