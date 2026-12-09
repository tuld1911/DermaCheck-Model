# Tổng hợp các lần huấn luyện

Sinh tự động từ `runs/<run>/` bởi `scripts/summarize_runs.py` — không cần PC.

## Siêu tham số chung (recipe giống nhau cho mọi run chính)

| Nhóm | Giá trị |
|---|---|
| Seed | 42 |
| Fine-tune 3 pha | head 3ep @ 0.001 → last2 5ep @ 0.0005 → all 24ep @ 0.0001 (warm-up 1, 1, 2 epoch) |
| Optimizer | AdamW, weight decay 0.05, betas (0.9, 0.999); cosine + warm-up |
| Batch | 24 × tích luỹ 2 = 48 (ResNet-50: xem bảng) |
| Mixed precision / channels-last / clip grad | True / True / 1.0 |
| Dừng sớm | sau 8 epoch không cải thiện |
| Loss | focal (γ = 2.0, label smoothing 0.1, trọng số lớp: none) |
| Mixup / CutMix | α = 0.2 / 1.0, xác suất 0.5, tỉ lệ chuyển 0.5 |
| Regularisation | dropout 0.3, drop-path 0.2 (theo từng model, xem bảng) |
| TTA khi test | gốc + lật ngang + lật dọc |
| EMA | tắt |
| Môi trường | torch 2.13.0+cu130, timm 1.0.28, NVIDIA GeForce RTX 4060 (7.6 GB) |

## Fitzpatrick17k-C, lấy mẫu cân bằng lớp (chọn theo macro-F1)

| Run | Model (timm) | Ảnh | Lấy mẫu | Batch | Dropout / drop-path | Epoch chạy | Epoch tốt nhất | Val (tiêu chí) | Test acc | Test macro-F1 | Thời gian |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `fitz3_convnext_tiny` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 32 | 30 | 0.7240 (macro-F1) | 0.8368 | 0.7459 | 14.8 phút |
| `fitz3_effnet_b0` | tf_efficientnet_b0.ns_jft_in1k | 256 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 32 | 26 | 0.6830 (macro-F1) | 0.7553 | 0.6701 | 9.2 phút |
| `fitz3_effnetv2s` | tf_efficientnetv2_s.in21k_ft_in1k | 300 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 28 | 20 | 0.7033 (macro-F1) | 0.7864 | 0.6956 | 19.4 phút |
| `fitz3_resnet50` | resnet50.a1_in1k | 224 | cân bằng lớp | 32×2 | 0.3 / 0.2 | 32 | 24 | 0.6147 (macro-F1) | 0.6768 | 0.6067 | 11.6 phút |

## Fitzpatrick17k-C, lấy mẫu tự nhiên (chọn theo accuracy)

| Run | Model (timm) | Ảnh | Lấy mẫu | Batch | Dropout / drop-path | Epoch chạy | Epoch tốt nhất | Val (tiêu chí) | Test acc | Test macro-F1 | Thời gian |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `fitz3n_convnext_tiny` | convnext_tiny.fb_in22k_ft_in1k | 224 | tự nhiên | 24×2 | 0.3 / 0.2 | 29 | 21 | 0.8516 (acc) | 0.8404 | 0.7179 | 12.0 phút |
| `fitz3n_effnet_b0` | tf_efficientnet_b0.ns_jft_in1k | 256 | tự nhiên | 24×2 | 0.3 / 0.2 | 32 | 26 | 0.8227 (acc) | 0.8303 | 0.7104 | 9.1 phút |
| `fitz3n_effnetv2s` | tf_efficientnetv2_s.in21k_ft_in1k | 300 | tự nhiên | 24×2 | 0.3 / 0.2 | 32 | 25 | 0.8402 (acc) | 0.8425 | 0.7260 | 20.3 phút |
| `fitz3n_resnet50` | resnet50.a1_in1k | 224 | tự nhiên | 32×2 | 0.3 / 0.2 | 28 | 20 | 0.8112 (acc) | 0.8114 | 0.6616 | 9.9 phút |

## Thí nghiệm tổng quát hoá — ConvNeXt-Tiny, DDI chỉ để test (reports/results_exp/comparison.md)

| Run | Model (timm) | Ảnh | Lấy mẫu | Batch | Dropout / drop-path | Epoch chạy | Epoch tốt nhất | Val (tiêu chí) | Test acc | Test macro-F1 | Thời gian |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `fitz3x_color` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 16×3 | 0.3 / 0.2 | 32 | 30 | 0.7462 (macro-F1) | 0.8425 | 0.7456 | 24.5 phút |
| `fitz3x_fairdisco` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 32 | 29 | 0.7349 (macro-F1) | 0.8268 | 0.7252 | 13.9 phút |
| `fitz3x_fine` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 28 | 20 | 0.7681 (macro-F1) | 0.8579 | 0.7601 | 11.7 phút |
| `fitz3x_fine_b0` | tf_efficientnet_b0.ns_jft_in1k | 256 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 32 | 32 | 0.7051 (macro-F1) | 0.8211 | 0.7244 | 8.5 phút |
| `fitz3x_fine_color` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 16×3 | 0.3 / 0.2 | 30 | 22 | 0.7770 (macro-F1) | 0.8662 | 0.7693 | 22.8 phút |
| `fitz3x_fine_color_s44` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 16×3 | 0.3 / 0.2 | 29 | 21 | 0.7778 (macro-F1) | 0.8636 | 0.7711 | 22.0 phút |
| `fitz3x_fine_color_s45` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 16×3 | 0.3 / 0.2 | 23 | 15 | 0.7867 (macro-F1) | 0.8588 | 0.7656 | 16.8 phút |
| `fitz3x_fine_r50` | resnet50.a1_in1k | 224 | cân bằng lớp | 32×2 | 0.3 / 0.2 | 31 | 23 | 0.6753 (macro-F1) | 0.7404 | 0.6452 | 10.3 phút |
| `fitz3x_fine_s44` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 28 | 20 | 0.7725 (macro-F1) | 0.8632 | 0.7710 | 11.7 phút |
| `fitz3x_fine_s45` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 24 | 16 | 0.7742 (macro-F1) | 0.8417 | 0.7526 | 9.8 phút |
| `fitz3x_fine_swin` | swin_tiny_patch4_window7_224.ms_in22k_ft_in1k | 224 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 18 | 10 | 0.7621 (macro-F1) | 0.8456 | 0.7559 | 8.5 phút |
| `fitz3x_fine_v2s` | tf_efficientnetv2_s.in21k_ft_in1k | 300 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 24 | 16 | 0.7601 (macro-F1) | 0.8338 | 0.7369 | 14.9 phút |
| `fitz3x_nomix` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 29 | 21 | 0.7317 (macro-F1) | 0.8149 | 0.7179 | 12.0 phút |
| `fitz3x_seed43` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 32 | 30 | 0.7261 (macro-F1) | 0.8342 | 0.7375 | 13.4 phút |
| `fitz3x_sog` | convnext_tiny.fb_in22k_ft_in1k | 224 | cân bằng lớp | 24×2 | 0.3 / 0.2 | 32 | 32 | 0.7302 (macro-F1) | 0.8325 | 0.7384 | 14.8 phút |

## Ghi chú

- `Epoch tốt nhất` lấy từ `best.pt` nếu có trên máy; nếu không, lấy epoch có chỉ số validation cao nhất trong `train_log.csv` theo đúng tiêu chí chọn checkpoint của run đó.
- Đường cong train từng epoch (loss, learning rate, chỉ số validation) nằm ở `runs/<run>/train_log.csv`; kết quả test chi tiết (precision / recall / F1 từng lớp, confusion matrix) ở `runs/<run>/test_report.json`.
- `Thời gian` = thời điểm kết thúc epoch cuối trong `train_log.csv`, **chưa gồm bước test cuối có TTA** — nên ngắn hơn thời gian tổng ghi trong luận văn khoảng 0,1–0,4 phút.
- Gói mã nguồn chỉ kèm `best.pt` của model production (`runs/fitz3_convnext_tiny`); các run khác có log, config và kết quả — train lại bằng `scripts/train.py`.
