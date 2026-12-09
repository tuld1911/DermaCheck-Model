# Dò hyperparameter — ConvNeXt-Tiny, recipe luận văn (lấy mẫu cân bằng)

Chọn **chỉ theo val macro-F1** của Fitzpatrick17k-C (điểm tốt nhất của mỗi run, trung bình 2 seed). Một yếu tố chỉ được đổi nếu tốt hơn cấu hình hiện tại ≥ 0.01 (≈ độ dao động val giữa các seed đã đo). Test / DDI / PAD không dùng để chọn.

| Yếu tố | Giá trị | val macro-F1 seed 42 | seed 43 | Trung bình | Δ so hiện tại | Chọn |
|---|---|---|---|---|---|---|
| Learning rate pha 3 | 1e-4 (hiện tại) | 0.7240 | 0.7261 | 0.7251 | +0.0000 |  |
| Learning rate pha 3 | 5e-5 | 0.7140 | 0.7109 | 0.7124 | -0.0127 |  |
| Learning rate pha 3 | 2e-4 | 0.7399 | 0.7405 | 0.7402 | +0.0151 | ✓ |
| Focal γ | 2 (hiện tại) | 0.7240 | 0.7261 | 0.7251 | +0.0000 | ✓ |
| Focal γ | 0 | 0.7195 | 0.7375 | 0.7285 | +0.0034 |  |
| Focal γ | 1 | 0.7303 | 0.7240 | 0.7272 | +0.0021 |  |
| Weight decay | 0.05 (hiện tại) | 0.7240 | 0.7261 | 0.7251 | +0.0000 | ✓ |
| Weight decay | 0.01 | 0.7303 | 0.7344 | 0.7324 | +0.0073 |  |

**Quyết định:** Learning rate pha 3 → 2e-4
