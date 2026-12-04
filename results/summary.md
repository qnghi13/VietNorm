# Kết quả

Sinh tự động bằng `python -m vlnorm.summary`. Chọn cấu hình theo dev; test chỉ chạy cấu hình cuối.

### dev

| model | seeds | ERR (mean ± std) | 95% CI (bootstrap) | P | R |
|---|---|---|---|---|---|
| qwen1.5b_r16 | 1 | 0.7219 ± 0.0000 | [0.6977, 0.7457] | 0.8136 | 0.7603 |
| lai | 1 | 0.0000 ± 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.0000 |
| qwen1.5b_5shot | 1 | -0.3375 ± 0.0000 | [-0.3948, -0.2807] | 0.1786 | 0.2135 |
| qwen1.5b_zs | 1 | -0.7041 ± 0.0000 | [-0.7931, -0.6246] | 0.0819 | 0.1044 |

### test

| model | seeds | ERR (mean ± std) | 95% CI (bootstrap) | P | R |
|---|---|---|---|---|---|
| lai | 1 | 0.0000 ± 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.0000 |
