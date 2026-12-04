# Kết quả

Sinh tự động bằng `python -m vlnorm.summary`. Chọn cấu hình theo dev; test chỉ chạy cấu hình cuối.

### dev

| model | seeds | ERR (mean ± std) | 95% CI (bootstrap) | P | R |
|---|---|---|---|---|---|
| lai | 1 | 0.0000 ± 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.0000 |
| qwen1.5b_5shot | 1 | -0.7289 ± 0.0000 | [-0.8273, -0.6372] | 0.1264 | 0.2172 |
| qwen1.5b_zs | 1 | -1.2004 ± 0.0000 | [-1.3360, -1.0731] | 0.0705 | 0.1404 |

### test

| model | seeds | ERR (mean ± std) | 95% CI (bootstrap) | P | R |
|---|---|---|---|---|---|
| lai | 1 | 0.0000 ± 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.0000 |
